![Activation Patching](./images/Layer-4-Patching.png)

### How to Look Inside a Transformer: Understanding Activation Patching

Large language models often feel like black boxes. You give them a prompt, billions of numbers multiply together, and a word pops out at the end. But if you want to know which specific part of the network actually made a decision, how do you find it?

In mechanistic interpretability, one of the sharpest tools for answering this question is **activation patching** (also known as causal tracing). Instead of just looking at the model's weights, you perform a controlled experiment on a live forward pass—swapping out internal memories mid-thought to see if it changes the model's mind.
Please have a look at [Competing Tokens](https://github.com/fahdev789/activation-patching-gpt2/blob/main/docs/activation-patching.md) blog post for more details.

---

## How do large language models make decisions, and what happens when different sub-components disagree?

[Contextual Likelihood](https://github.com/fahdev789/activation-patching-gpt2/blob/main/docs/contextual-likelihood.md)
![Cat vs Catcher](./images/catcher-cat.png)



## 🗺️ Research Progression & Repository Map

This workspace documents a four-stage investigation into how GPT-2 processes semantic features and repeated entities across layers:

1. **[Baseline Patching & Logit Lens (`notebooks/` & `src/`)](./notebooks)** — Built reproducible `TransformerLens` pipelines (`gpt2-small` / `gpt2-medium`) comparing residual-stream patching, attention-vs-MLP recovery, and direct head attribution (`hook_z @ W_O`).
2. **[LayerNorm & Logit-Difference Mechanics (`GPT2-logit-lens/`)](./GPT2-logit-lens)** — Formalised why raw logits shift counterintuitively under prompt corruption and proved why target-vs-foil logit differences cancel additive shifts but remain sensitive to multiplicative LayerNorm rescaling.
3. **[Repeated-Entity Prototype (`identical-entity-circuits/`)](./identical-entity-circuits)** — Investigated how GPT-2 Medium processes identical names in distinct grammatical roles (*"John gave a bag to John"*), identifying the BPE whitespace tokenization confound (`"John"` vs `" John"`).
4. **[Identical-Name Circuit Discovery (Spin-Off Repository)](https://github.com/fahdev789/Identical-name-circuit-discovery)** — Isolated repeated-name sensitivity using minimal pairs (`John -> John` vs `John -> Michael`), discovering candidate heads **L1H4**, **L6H4**, and **L7H11** and testing causal recovery with leading-space controls.





## References

- Neel Nanda et al., [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)
- nostalgebraist, [interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)
- Meng et al., [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262) — causal tracing / activation patching

## License

MIT — see [LICENSE](LICENSE).
