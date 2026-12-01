![Cat War Model Eyes](./tug-of-war.png)

# Unveiling the Tug-of-War Inside Transformers: A Tale of Attention & MLP Patching

How do large language models make decisions, and what happens when different sub-components disagree? 

By leveraging **activation patching** (also known as causal intervention), I recently conducted an experiment using `TransformerLens` on GPT-2 Medium to see how the model processes contexts like *"My dog is a good [blank]"* vs. *"My cat is a good [blank]"*. Specifically, I looked under the hood at **Layer 4** to see how patching the Attention outputs versus the MLP outputs influences the final token predictions.

The results revealed a fascinating internal tug-of-war!

---

## The Core Setup: Clean vs. Corrupt
* **Clean Prompt:** `"My dog is a good"` (Target prediction: `" dog"` or similar canine tokens)
* **Corrupt Prompt:** `"My cat is a good"` (Target prediction: `" cat"` or feline equivalents)

I wanted to see what happens when I surgically swap (patch) the activation from the clean run into the corrupt run at Layer 4. If a component is highly responsible for translating the subject ("dog" vs "cat") into the output prediction, patching its activation should restore the "clean" output behavior.

Here is what I discovered:

### 1. The Tug-of-War: Attention vs. MLP
When evaluating recovery performance on the correct token (`" dog"`), I got these initial metrics:
* **Attention Recovery (Layer 4):** `+0.257`
* **MLP Recovery (Layer 4):** `-0.141`

#### What does this mean?
* **Attention is helpful:** A positive recovery score of **25.7%** means that the Attention head outputs at Layer 4 are actively working to steer the model back to the correct context (`" dog"`). It is carrying the positional and relational information from the subject word forward.
* **MLP is counter-acting (Negative Recovery):** The MLP layer at Layer 4 registered a **negative recovery (-14.1%)**. Patching the MLP actually made the model *more* confident in the corrupted context! It acts as an opposing force, pushing the model away from the correct token.

---

## Visualizing the Probability Shifts
When I looked directly at the output probabilities for the top candidate tokens, the mechanism of this tug-of-war became clear:

* **Under Attention Patching:** The probability of the corrupt token `" cat"` dropped to **14.61%**, while friendly alternative tokens like `" friend"` grew to **9.91%**.
* **Under MLP Patching:** The probability of the corrupt token `" cat"` stayed higher at **15.54%**, while alternative options remained suppressed.

This shows that the MLP layer in Layer 4 is reinforcing the existing corrupted context (doubling down on the feline prompt), while the Attention layer acts as a gateway trying to introduce the patched "dog" context.

---

## The Curious Case of 'Catcher' (Why Token Baselines Matter)
During the experiment, I ran a second phase where I changed the "corrupted target token" from `" cat"` to `" catcher"`.

Instantly, my normalized recovery metrics fell near zero (~0.002). Why?

This highlights an invaluable lesson in mechanistic interpretability: **contextual likelihood**. In the prompt *"My cat is a good..."*, the word `" catcher"` has an extremely low probability (~0.05%) compared to a contextually rich word like `" cat"` (~15%). Because `" catcher"` is naturally highly improbable, subtracting its logit from the target `" dog"` logit results in a value dominated almost entirely by the fluctuations of `" dog"` itself.

To measure meaningful informational routing, my "corrupt" and "clean" reference points must both be realistic, competing hypotheses in the eyes of the model!

---

## Summary
Mechanistic interpretability shows me that a Transformer isn't just a unified decision-maker; it is an ecosystem of competing components. At Layer 4, the **Attention output** acts as the explorer trying to steer the model towards patched facts, while the **MLP output** acts as a stabilizer, doubling down on the prompt's established local context.
