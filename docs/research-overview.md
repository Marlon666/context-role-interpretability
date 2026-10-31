# What we study

Consider a story saying that Alice reported that Bob was injured. A model can learn to answer “Who reported it?” and “Who was injured?” Yet accuracy alone does not tell us what inside the model caused either answer.

Our current task is **event argument extraction**: given a news passage, a marked event, and a role, select the corresponding words in the passage. The role can refer to a person, organization, place, object, or another event participant. We therefore study event roles, not exclusively people or social cognition.

## Where the interpretability is

We record the model's intermediate numerical representations. At a chosen layer, we replace the representation at the role-question positions with a representation produced by another input, then allow the remaining layers to compute the answer.

If the answer changes in the predicted direction more than carefully matched controls, this is evidence that the replaced information can causally influence the output. This is **activation patching**, also called an interchange intervention. It is stronger evidence of functional use than a classifier that merely reads information from a hidden state, or an attention visualization.

In the main experiment, a recipient asks role A. A replacement input asks role B. For cross-story tests, that replacement input comes from a different story with the same event type and compatible roles. The recipient retains its own story. We test whether its answer changes to the role-B participant **in the recipient story**, rather than copying a name from the other story.

Training updates the encoder and a span-prediction head. Patching afterward changes temporary activations, not learned parameters. We replace a group of token representations; we do not identify and turn off a unique “person neuron.”

## What is established

- Three independently seeded models learn the supervised task.
- At the DEV-selected second transformer block, role-query states exert a large, controlled influence on answer selection in matched comparisons.
- The effect transfers across a fixed bank of different training stories, including reversed answer order.
- Wrong answers transfer too. The effect demonstrates control of question-conditioned behavior, not a general improvement in reasoning.

## What remains unresolved

The transferable information could include the role word's identity, expected answer type, or event-schema associations. Whole-vector replacement mixes these possibilities. It does not isolate a unique abstract role representation.

The masked-replacement controls remain above random controls, but both fail the preset rule for preserving the original effect. Masking also changes the inputs and attention normalization, so failure does not prove that the removed facts are necessary.

The model performs poorly on arguments in a different sentence from the trigger. This is a useful descriptive error pattern, not evidence that sentence distance is itself the internal cause.

## Relation to the original proposal

The original proposal was *Empathic Phrases or Contextual Understanding? Probing and Testing Context Use in Empathy Detection*. Its broader question—whether a model uses contextual relationships rather than convenient wording—remains. The application and measured target changed: RAMS offers explicit, human-annotated roles and answer spans. The earlier empathy work remains in this repository as exploratory history; its labels measure expressed interpretative empathy, not factual understanding or a psychological trait.
