# How to Look Inside a Transformer: Understanding Activation Patching

Large language models often feel like black boxes. You give them a prompt, billions of numbers multiply together, and a word pops out at the end. But if you want to know *which specific part* of the network actually made a decision, how do you find it?

In mechanistic interpretability, one of the sharpest tools for answering this question is **activation patching** (also known as causal tracing). Instead of just looking at the model's weights, you perform a controlled experiment on a live forward pass—swapping out internal memories mid-thought to see if it changes the model's mind.

![Activation Patching Diagram](/images/Layer-4-Patching.png)

Here is how activation patching works, step by step, using a simple sentence completion task.

---

## Step 1: Set Up Two Prompts (Clean vs. Corrupted)

To isolate a specific behavior, we start with two nearly identical inputs that lead to two different predictions:

* **The Clean Prompt:** `"My dog is a good"`
* **The Corrupted Prompt:** `"My cat is a good"`

We measure how strongly the model prefers the next word `" dog"` over `" cat"` by looking at the **logit difference** (`logit(" dog") - logit(" cat")`). 

When we run each prompt normally without any interference, we establish our two baselines:
* **Clean Baseline:** The model strongly favors `" dog"`, giving a logit difference of **+2.45**.
* **Corrupted Baseline:** The model strongly favors `" cat"`, giving a logit difference of **-1.47**.

> [!NOTE]
> Using logit difference rather than raw probabilities gives us a clean, linear metric to measure how much a specific intervention pushes the model from one answer toward the other.

---

## Step 2: Run the Model and Cache the Corrupted State

Next, we run the corrupted prompt (`"My cat is a good"`) through the transformer and save—or cache—the internal activations (the numerical representations) at every layer and component. Think of this as taking a snapshot of the model's brain while it is thinking about cats.

---

## Step 3: Perform the Patch (The "Brain Surgery")

Now comes the experiment. We run the **clean prompt** (`"My dog is a good"`) through the transformer. Everything proceeds normally through the early layers—the model starts off building a "clean state" based on the word `"dog"`.

However, when the forward pass reaches a specific target—in this case, a component in **Layer 4**—we intervene:
1. **Cut off the clean path:** We block the clean activations from entering that specific component.
2. **Patch in the corrupted activations:** We overwrite that component's output with the cached activations from our `"cat"` run.

---

## Step 4: Observe the Mixed State

From Layer 4 onward, the transformer finishes its forward pass in a **mixed state**. Most of the network still has the context from the clean `"dog"` prompt, except for that single patched component in Layer 4, which is now broadcasting `"cat"` signals to all the late layers and the final unembedding step.

---

## Step 5: Measure the Causal Impact

Finally, we check the output logit difference (`dog - cat`) of this patched run and compare it against our baselines (`+2.45` and `-1.47`):

| Patched Run Outcome | Interpretation |
| :--- | :--- |
| **Drops sharply toward `-1.47`** | That single component in Layer 4 was **causally responsible** for carrying the `"dog"` vs. `"cat"` distinction forward. Overwriting it broke the model's original prediction. |
| **Stays near `+2.45`** | That component **did not matter** for this task. The rest of the network easily recovered using information routed through other layers or attention heads. |

![Layer 4](./tokens-comparison.png)

---

## Try It Yourself

Want to run this experiment on your own? You can reproduce the Layer 4 intervention and sweep across other layers using the code in this repository:

### 1. Setup
Clone the repository and install the required dependencies:

```bash
git clone https://github.com/fahdev789/activation-patching-gpt2
cd activation-patching-gpt2
pip install -r requirements.txt
```

### 2. Run the Experiment
* **Interactive Walkthrough:** Open `notebooks/Logit_Explosion_Metric.ipynb` to run the clean/corrupted baselines, perform the Layer 4 patch, and visualize patching results across the entire model.
* **Core Script:** Check out `src/patching_sweep.py` to see the underlying hook implementation.

---

## Why Activation Patching Matters

By repeating this exact process across every layer, attention head, and MLP in a model, researchers can map out the exact "circuits" responsible for specific behaviors—whether that's recalling factual knowledge, tracking syntax, or avoiding harmful outputs. Instead of guessing what a neural network is thinking, activation patching lets us prove which parts actually do the work.
