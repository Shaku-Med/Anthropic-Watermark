"""
A green-list statistical watermark for LLM text, in the style of
Kirchenbauer et al., "A Watermark for Large Language Models" (2023).

Two independent pieces:

  * WatermarkLogitsProcessor -- plugs into HuggingFace `model.generate()` and
    biases sampling toward a secret, context-dependent subset of the vocabulary.
  * WatermarkDetector -- given the same key, re-derives those subsets and runs a
    one-sided z-test on how many tokens landed in them.

The core logic is pure numpy, so the detector and the simulation below run with
no torch and no model download. torch is imported lazily, only if you actually
use the logits processor.

    python watermark.py            # runs the simulation
    python watermark.py --help     # options
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

# 64-bit LCG multiplier (Knuth). Used to mix context tokens into an RNG seed.
_MULT = 6364136223846793005
_MASK = (1 << 63) - 1


@dataclass
class WatermarkConfig:
    vocab_size: int
    gamma: float = 0.25       # fraction of vocab that is "green" at each step
    delta: float = 2.0        # logit bonus added to green tokens
    hash_key: int = 15485863  # the secret; detection is impossible without it
    context_width: int = 1    # how many preceding tokens seed the split


class GreenList:
    """Derives the secret green-list for a given token context."""

    def __init__(self, cfg: WatermarkConfig):
        self.cfg = cfg
        self.size = max(1, int(cfg.gamma * cfg.vocab_size))

    def _seed(self, context: np.ndarray) -> int:
        h = self.cfg.hash_key
        for tok in context:
            h = (h * _MULT + int(tok) + 1) & _MASK
        return h

    def ids_for(self, context: np.ndarray) -> np.ndarray:
        """Green token ids following `context` (the last context_width tokens)."""
        rng = np.random.default_rng(self._seed(context))
        return rng.permutation(self.cfg.vocab_size)[: self.size]

    def mask_for(self, context: np.ndarray) -> np.ndarray:
        """Boolean mask over the vocabulary, True where green."""
        mask = np.zeros(self.cfg.vocab_size, dtype=bool)
        mask[self.ids_for(context)] = True
        return mask


# --------------------------------------------------------------------------
# Embedding
# --------------------------------------------------------------------------

def make_logits_processor(cfg: WatermarkConfig):
    """Build a torch LogitsProcessor. Imported lazily so numpy-only use works."""
    import torch
    from transformers import LogitsProcessor

    green = GreenList(cfg)

    class WatermarkLogitsProcessor(LogitsProcessor):
        def __call__(self, input_ids: "torch.LongTensor",
                     scores: "torch.FloatTensor") -> "torch.FloatTensor":
            k = cfg.context_width
            for b in range(input_ids.shape[0]):
                context = input_ids[b, -k:].detach().cpu().numpy()
                if context.size < k:
                    continue  # not enough context yet; leave this step unmarked
                ids = torch.as_tensor(green.ids_for(context),
                                      device=scores.device, dtype=torch.long)
                scores[b, ids] += cfg.delta
            return scores

    return WatermarkLogitsProcessor()


def generate_watermarked(model, tokenizer, prompt: str, cfg: WatermarkConfig,
                         max_new_tokens: int = 200, temperature: float = 0.9):
    """Convenience wrapper around model.generate(). Requires torch+transformers.

    Sampling must be enabled -- greedy decoding ignores most of the bias and
    embeds a much weaker signal.
    """
    import torch
    from transformers import LogitsProcessorList

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            max_new_tokens=max_new_tokens,
            logits_processor=LogitsProcessorList([make_logits_processor(cfg)]),
        )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                            skip_special_tokens=True)


# --------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------

@dataclass
class DetectionResult:
    n_scored: int
    n_green: int
    green_fraction: float
    z_score: float
    p_value: float
    watermarked: bool

    def __str__(self) -> str:
        verdict = "WATERMARKED" if self.watermarked else "no watermark detected"
        return (f"{verdict:<24} z={self.z_score:6.2f}  p={self.p_value:.2e}  "
                f"green {self.n_green}/{self.n_scored} "
                f"({self.green_fraction:.1%})")


class WatermarkDetector:
    def __init__(self, cfg: WatermarkConfig, z_threshold: float = 4.0):
        self.cfg = cfg
        self.green = GreenList(cfg)
        self.z_threshold = z_threshold

    def detect_ids(self, token_ids) -> DetectionResult:
        ids = np.asarray(token_ids, dtype=np.int64)
        k = self.cfg.context_width
        if ids.size <= k:
            raise ValueError("text too short to score")

        n_green = 0
        for i in range(k, ids.size):
            if self.green.mask_for(ids[i - k:i])[ids[i]]:
                n_green += 1

        T = ids.size - k
        g = self.cfg.gamma
        z = (n_green - g * T) / np.sqrt(T * g * (1 - g))
        return DetectionResult(
            n_scored=T,
            n_green=n_green,
            green_fraction=n_green / T,
            z_score=float(z),
            p_value=float(norm.sf(z)),
            watermarked=bool(z >= self.z_threshold),
        )

    def detect_text(self, text: str, tokenizer) -> DetectionResult:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        return self.detect_ids(ids)


# --------------------------------------------------------------------------
# Simulation -- runs with no model, so you can see the statistics work
# --------------------------------------------------------------------------

class FakeLM:
    """Stand-in for a real model: emits a Zipf-shaped distribution per step.

    `temperature` here controls entropy, which is the thing that actually
    governs how much watermark signal a span of text can carry.
    """

    def __init__(self, vocab_size: int, temperature: float, seed: int = 0):
        self.vocab_size = vocab_size
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)
        ranks = np.arange(1, vocab_size + 1)
        self.base = np.log(1.0 / ranks)  # Zipf-ish log-probs

    def logits(self) -> np.ndarray:
        shuffled = self.rng.permutation(self.vocab_size)
        out = np.empty(self.vocab_size)
        out[shuffled] = self.base
        return out / self.temperature


def sample_tokens(lm: FakeLM, cfg: WatermarkConfig, n: int,
                  watermark: bool, seed: int = 1) -> np.ndarray:
    green = GreenList(cfg)
    rng = np.random.default_rng(seed)
    ids = list(rng.integers(0, cfg.vocab_size, size=cfg.context_width))

    for _ in range(n):
        logits = lm.logits()
        if watermark:
            context = np.array(ids[-cfg.context_width:])
            logits = logits + cfg.delta * green.mask_for(context)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        ids.append(int(rng.choice(cfg.vocab_size, p=p)))

    return np.array(ids)


def paraphrase(ids: np.ndarray, fraction: float, vocab_size: int,
               seed: int = 7) -> np.ndarray:
    """Crude stand-in for editing: replace a fraction of tokens at random."""
    rng = np.random.default_rng(seed)
    out = ids.copy()
    idx = rng.choice(out.size, size=int(fraction * out.size), replace=False)
    out[idx] = rng.integers(0, vocab_size, size=idx.size)
    return out


def run_simulation(vocab_size: int, n_tokens: int, gamma: float,
                   delta: float, temperature: float) -> None:
    cfg = WatermarkConfig(vocab_size=vocab_size, gamma=gamma, delta=delta)
    lm = FakeLM(vocab_size, temperature)
    det = WatermarkDetector(cfg)

    print(f"vocab={vocab_size}  tokens={n_tokens}  gamma={gamma}  "
          f"delta={delta}  temp={temperature}")
    print(f"chance green fraction = {gamma:.1%}\n")

    clean = sample_tokens(lm, cfg, n_tokens, watermark=False, seed=1)
    marked = sample_tokens(lm, cfg, n_tokens, watermark=True, seed=2)

    print("unwatermarked text   ", det.detect_ids(clean))
    print("watermarked text     ", det.detect_ids(marked))

    print("\nwatermarked text, wrong key (someone without the secret):")
    wrong = WatermarkDetector(WatermarkConfig(
        vocab_size=vocab_size, gamma=gamma, delta=delta, hash_key=99991))
    print("                     ", wrong.detect_ids(marked))

    print("\nediting attack -- fraction of tokens replaced:")
    for frac in (0.1, 0.2, 0.3, 0.5):
        edited = paraphrase(marked, frac, vocab_size)
        print(f"  {frac:>4.0%} edited        ", det.detect_ids(edited))

    print("\nshort excerpts (detection needs length):")
    for n in (25, 50, 100, 200):
        if n < marked.size:
            print(f"  first {n:>3} tokens   ", det.detect_ids(marked[:n]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vocab-size", type=int, default=8000)
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--gamma", type=float, default=0.25)
    ap.add_argument("--delta", type=float, default=2.0)
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="higher = more entropy = more room to hide signal")
    args = ap.parse_args()
    run_simulation(args.vocab_size, args.tokens, args.gamma,
                   args.delta, args.temperature)


if __name__ == "__main__":
    main()