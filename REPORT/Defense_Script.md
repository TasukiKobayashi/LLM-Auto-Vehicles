# Defense Presentation Script
**Thesis:** Autonomous Driving Car End-to-End Using Machine Learning Methods
**Student:** Dinh Duc Anh (22BA13010 — ICT) · **Supervisor:** Le Nhu Chu Hiep

> Spoken script mapped 1-to-1 to `Slides.pdf` (19 slides). Target talk length **~15 minutes**,
> leaving 10–15 min for questions. Times are guidelines — speak slowly and pause on each figure.
> Text in *(italics)* are delivery cues, not things to read aloud.

---

## Slide 1 — Title  *(~30 s)*

"Good morning/afternoon. My name is Dinh Duc Anh. Thank you for being here.
Today I will present my bachelor thesis: *Autonomous Driving Car End-to-End Using Machine
Learning Methods*, supervised by Mr. Le Nhu Chu Hiep.

In short, this work builds a self-driving agent that you can control with **natural language** —
you simply tell the car what to do, and it drives, in a closed-loop simulator."

*(Then advance.)*

---

## Slide 2 — Outline  *(~20 s)*

"I will start with the motivation and problem, then briefly cover related work. Next I describe
the dataset I built, then the method — the model architecture and training. After that I present
the closed-loop results and ablations, and finally the system implementation and conclusion."

---

## Slide 3 — Introduction: Motivation  *(~1 min 15 s)*

"Autonomous driving has progressed a lot, but two problems remain.

First, modern systems still fail in **long-tail events** — rare, unusual situations they were not
trained for — and in dense urban scenes.

Second, and central to this thesis, is **interaction**. Today a passenger or a navigation app
cannot simply *tell* the car, in natural language, where to go or what to watch out for. Cars
take fixed inputs: a GPS point, a discrete command.

*(Point to the figure.)* The idea of this work, shown on the right, is to put a **Large Language
Model** in the loop. The LLM brings reasoning and language understanding, so the car can read a
human instruction and a sensor stream and produce control in real time — a closed loop with the
environment.

So the question I ask is: *can we build a closed-loop driving system on top of an LLM that is
steered by natural language?*"

---

## Slide 4 — Introduction: Problem Statement  *(~1 min)*

"Why is this hard? Two reasons.

Conventional end-to-end models use **fixed-format inputs** — sensors plus a sparse target waypoint
plus a discrete command. They cannot understand free-form language.

And most existing LLM-based driving methods only work **open-loop**: they generate an action and
compare it to an expert, but the action is *never actually executed* in the environment. That
hides cumulative error, ignores temporal consistency, and ignores human interaction.

So my goal is a system that is **closed-loop, end-to-end, and language-conditioned** — it follows
free-form instructions and reacts to real-time human notices, while actually driving."

---

## Slide 5 — Objectives & Contributions  *(~1 min)*

"My objectives were: to process camera and LiDAR *together with* language and directly output
control; to reuse a **frozen** pre-trained LLM through small bridging modules so training stays
cheap; and to build a language-guided dataset and evaluate it closed-loop.

The contributions are three. First, the end-to-end closed-loop language-guided **framework**.
Second, a **dataset** of about 64,000 instruction-following clips — roughly 464,000 instructions.
Third, closed-loop **evaluation** on the language-guided LangAuto benchmark, including misleading
and adversarial scenarios."

---

## Slide 6 — Related Works  *(~1 min)*

"Briefly, the related work falls into a few groups.

End-to-end driving models like UniAD, InterFuser, TCP and LAV drive well, but cannot talk to a
human and are hard to explain.

Multi-modal **sensor fusion** fuses camera and LiDAR into a Bird's-Eye-View representation — I use
this idea in my vision encoder.

**LLMs and vision-LLMs** — LLaMA, Vicuna, LLaVA — give strong reasoning and instruction following.

LLM-based driving methods like GPT-Driver and DriveGPT4 exist, but are mostly **open-loop**.

Finally, on benchmarks: older CARLA benchmarks use discrete commands or waypoints; the **LangAuto**
benchmark I use instead drives the agent *only* by natural language."

---

## Slide 7 — Dataset: Simulation Environment  *(~1 min)*

"Now the dataset. Everything runs in **CARLA**, a realistic closed-loop driving simulator.

*(Point to the towns.)* The data covers **8 towns** — highways, intersections, roundabouts, single
and multi-lane roads — and a wide range of **weather and daylight** conditions: clear, rain,
cloudy, at night, noon and sunset. This broad coverage is deliberate, to push generalization."

---

## Slide 8 — Dataset: Sensor & Control Data Collection  *(~1 min)*

"To collect data I use a **rule-based expert** with privileged access to the simulator, which
drives about **3 million frames** over 2,500 routes.

The sensor suite is four RGB cameras — front, two side cameras at 60 degrees, and a rear camera —
at 800×600 with a 100-degree field of view, plus a cropped focus view for distant traffic lights.
A 64-channel LiDAR completes the setup.

*(Point to figure.)* Each frame stores the images, the LiDAR, and the expert's control action,
later annotated with navigation and notice instructions."

---

## Slide 9 — Dataset: Parsing & Language Annotation  *(~1 min)*

"The raw frames are then **parsed into clips**. Each clip corresponds to one navigation instruction
— for example, the frames from the start to the end of a left turn become one clip labeled with a
'turn left' instruction.

When an adversarial event happens, I add a **notice instruction** at exactly that frame, like a
passenger warning the driver.

In total: about **64,000 clips** and **464,000 instructions**, each clip 2 to 20 seconds. There
are 56 instruction types, each phrased eight different ways using ChatGPT, and I deliberately
include **misleading** instructions and **connected** multi-step instructions."

---

## Slide 10 — Methods: Overall Pipeline  *(~1 min 15 s)*

"This is the overall model. It has two main parts.

*(Trace the flow left to right.)* First a **vision encoder** turns the multi-view camera and LiDAR
of each frame into a small set of **visual tokens**. Then a **token reducer** and adapters feed
those tokens — interleaved with the tokenized language instruction — into a **frozen Large Language
Model**. The LLM predicts future **waypoints** and a flag for whether the instruction is completed.
Finally **PID controllers** turn the waypoints into steering, throttle and brake, which go back to
the simulator — closing the loop.

The key idea: *sensors → vision encoder → token reducer → frozen LLM → waypoints → PID → control.*"

---

## Slide 11 — Methods: Vision Encoder  *(~1 min)*

"The vision encoder, in more detail.

Images go through a **ResNet** backbone and a transformer that fuses the different camera views.
The LiDAR goes through **PointPillars** and PointNet to form BEV queries. A **BEV decoder** then
produces three kinds of tokens: BEV tokens, waypoint tokens, and a traffic-light token.

Importantly, the encoder is **pre-trained** on perception tasks — object detection, traffic-light
status, and waypoint prediction — and then **frozen**. As I'll show in the ablation, this
pre-training is the single most important design choice."

---

## Slide 12 — Methods: Language Model Planner  *(~1 min)*

"The LLM is the 'brain'. It reasons jointly over the visual tokens and the instruction tokens.

A tokenizer encodes the navigation and notice instructions. Because each frame produces hundreds
of visual tokens — too many for the LLM — a **query-based token reducer**, a Q-Former, compresses
them to just a few per frame. Adapters then read the LLM's output to predict the **waypoints** and
the **instruction-completed** flag, and PID turns waypoints into control.

The crucial point: **only the token reducer and the adapters are trained**. The vision encoder and
the LLM stay frozen. That keeps training tractable and data-efficient, and preserves the LLM's
reasoning ability."

---

## Slide 13 — Methods: Training & Evaluation  *(~1 min)*

"Training has **two stages**: first the vision encoder is pre-trained on the 3 million frames; then
the system is fine-tuned for instruction following, with only the bridging modules trainable.
Misleading commands are labeled 'completed' shortly after they appear, so the model learns to
**reject** them.

For evaluation I use three CARLA metrics: **Route Completion**, **Infraction Score**, and the main
one, **Driving Score**, which is their product.

The **LangAuto benchmark** has three tracks: the standard one for instruction following,
**LangAuto-Notice** for real-time human notices, and **LangAuto-Sequential** for long merged
instructions."

---

## Slide 14 — Results: LLM Backbones  *(~1 min 15 s)*

"First result: which language backbone works best.

*(Point to the table.)* A **randomly initialized** LLM drives poorly — Driving Score around 10 to
20. Every **pre-trained** LLM does dramatically better. And the multi-modal vision-language model,
**LLaVA-v1.5**, is the best across all three route lengths — 36, 51, and 67.

The takeaway: the language and multi-modal priors of a pre-trained model are essential. You cannot
just train a 7-billion-parameter model from scratch on this data."

---

## Slide 15 — Results: Notice Handling  *(~1 min)*

"Second: does the human notice actually help?

*(Point to the table.)* Yes. When notices are available, the **Infraction Score rises** — 0.81 to
0.87 — and vehicle collisions drop by roughly half, along with red-light violations. The model uses
the real-time warning to drive more safely.

*(Point to the figure.)* And here is rejection in action: given a misleading instruction — 'turn
right' on a left-only lane — the model does **not** obey. It produces a slower, safe path that
respects the scene."

---

## Slide 16 — Results: Ablation Studies  *(~1 min)*

"Third: which components matter.

*(Point to the table.)* Removing the **token reducer** or the **BEV tokens** each hurts safety and
progress. But by far the biggest effect is removing **visual pre-training** — the Driving Score
collapses from 36 down to 17. So strong perception pre-training is the foundation everything else
stands on.

Two smaller findings: a frame **sample rate of 2** is best, and keeping about **25% of the notice
data** during training is the best trade-off."

---

## Slide 17 — System Implementation  *(~45 s)*

"On implementation: I reuse the CARLA Leaderboard and ScenarioRunner harness for sensors, routes,
and infraction scoring, and build the learning side — the vision encoder, the frozen-LLM stack,
the agent glue, and data collection — on top.

The control stack is the standard *sensors → waypoints → PID* spine; the language layer simply
replaces a single fixed prediction head. The main practical limit is memory: the 7-billion-parameter
LLM dominates, which is exactly why the frozen-backbone design matters — we never store its
gradients."

---

## Slide 18 — Conclusion & Future Work  *(~45 s)*

"To conclude: I built an end-to-end, closed-loop, **language-guided** driving framework — a frozen
vision encoder, a frozen LLM, and small trainable bridging modules. It follows complex
instructions, uses human notices to cut collisions, and rejects misleading commands. And the
ablations show perception pre-training dominates performance.

For future work: smaller or quantized backbones for real embedded hardware; having the agent
**explain** its decisions in language; and bridging the simulation-to-reality gap on real sensors."

---

## Slide 19 — Thank You  *(~10 s)*

"That concludes my presentation. Thank you for your attention — I'm happy to take your questions."

---

# Anticipated Questions & Answers

**Q1. Why freeze the LLM instead of fine-tuning it?**
Freezing preserves the reasoning ability learned from massive text/vision data and keeps training
tractable on limited hardware — we never store the 7B model's gradients. The ablation shows a
randomly initialized (i.e. non-pretrained) backbone fails, confirming the prior is what matters,
not task-specific fine-tuning of the whole model.

**Q2. How does the car *reject* a misleading instruction?**
During training, misleading commands are labeled "completed" about one second after they appear, so
the model learns to stop acting on them and fall back to safe behavior until a valid instruction
arrives. At inference, the instruction-completion flag signals this.

**Q3. What is the role of the Q-Former / token reducer?**
Each frame yields hundreds of visual tokens — too many for the LLM's context, especially over a
sequence of frames. The Q-Former uses a few learnable queries to compress them to ~4 tokens per
frame. The ablation shows replacing it with naive downsampling drops the Driving Score (36→32).

**Q4. Why closed-loop instead of open-loop evaluation?**
Open-loop compares predicted actions to an expert but never executes them, so it hides cumulative
error and temporal inconsistency. Closed-loop runs the agent in the live simulator, which is the
only honest test of a driving policy.

**Q5. What do Driving Score, Route Completion, and Infraction Score mean?**
Route Completion is the fraction of the route distance completed. Infraction Score starts at 1.0
and is discounted for each collision or traffic violation. Driving Score = RC × IS, capturing both
progress and safety — it is the primary metric.

**Q6. Why LiDAR *and* cameras? Isn't camera enough?**
Cameras give dense semantics; LiDAR gives accurate geometry. The ablation removing BEV (LiDAR-derived)
tokens shows the Infraction Score drops (0.81→0.72) — the geometry helps detect obstacles and road
structure, improving safety.

**Q7. What are the limitations?**
It runs only in simulation; the 7B LLM is heavy for embedded deployment; and performance still
depends heavily on the quality of perception pre-training. These motivate the future-work items.

**Q8. How is your dataset different from standard driving datasets?**
Standard datasets store only sensors + expert waypoints. Mine adds a natural-language layer —
navigation instructions, real-time notice instructions, misleading instructions, and connected
multi-step instructions — plus a multi-view camera setup and very broad weather/town coverage.

**Q9. Is this your own model or based on existing work?**
The framework builds on established components — CARLA, transformer-based camera/LiDAR fusion, a
pre-trained LLM, BLIP-2-style token reduction, and the standard PID control stack. My contribution
is integrating them into a closed-loop, language-conditioned driving system and evaluating it.
*(Answer honestly per your program's expectations.)*

---

# Delivery Tips
- **Rehearse to ~15 min.** If you run long, compress slides 6, 11, 17 — they are supporting detail.
- **Lead with the figure** on every visual slide; let the examiners look, then explain.
- Know these numbers cold: **64K clips / 464K instructions**, **3M frames**, **DS 36.2 (LLaVA)**,
  **pre-training ablation 36→17**, **notice IS 0.81→0.87**.
- If you blank on a question, restate it, then answer the part you know. It is fine to say
  "that's a good direction for future work."
- Keep a pointer ready for the architecture (slide 10) and the results tables (slides 14–16).
