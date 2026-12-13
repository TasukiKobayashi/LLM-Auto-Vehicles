# LLMNotebook — Defense Review & Presentation Script (8-Minute Version)
**Thesis:** Autonomous Driving Car End-to-End Using Machine Learning Methods
**Student:** Dinh Duc Anh (22BA13010 — ICT) · **Supervisor:** MSc. Le Nhu Chu Hiep
**Format:** max 8 min presentation + Q&A · Mapped 1-to-1 to the updated `Slides.pdf` (**17 slides**)

> Target spoken time: **~7 min 30 s** — a safe margin under the 8-minute cap.
> Text in *(italics)* are delivery cues — do not read aloud.

---

## Part 1 — One-Paragraph Briefing (the elevator pitch)

This thesis builds a self-driving agent you control with **natural language**. A frozen vision encoder fuses 4 cameras + LiDAR into compact visual tokens; a **frozen 7B LLM** reasons over those tokens plus the tokenized instruction and predicts **waypoints** and an **instruction-completed flag**; PID controllers turn waypoints into steering/throttle/brake, executed live in CARLA — a true **closed loop**. Only tiny bridging modules (Q-Former + adapters) are trained. Trained on **~64K clips / ~464K instructions** (from ~3M expert frames), evaluated on the language-only **LangAuto** benchmark. Best backbone **LLaVA-v1.5: DS 36.2** (Short 50.6, Tiny 66.5). Human notices raise IS **0.81→0.87** and halve collisions; sequential instructions cost only ~2 DS; removing visual pre-training collapses DS **36.2→16.9** — perception pre-training dominates.

---

## Part 2 — Slide-by-Slide Script (~7½ min)

### Slide 1 — Title *(~12 s)*
"Good morning. I am Dinh Duc Anh, presenting my bachelor thesis: *Autonomous Driving Car End-to-End Using Machine Learning Methods*, supervised by MSc. Le Nhu Chu Hiep — a self-driving agent you steer with natural language, closed-loop in a realistic simulator."

### Slide 2 — Outline *(~8 s)*
"I'll cover motivation, related work, the dataset, the method, results, and conclusion."

### Slide 3 — Motivation *(~35 s)*
"Two gaps remain in autonomous driving: systems fail in **long-tail events**, and there's no **interaction** — a passenger cannot simply *tell* the car what to do. *(Point to figure.)* My idea: put an **LLM in the loop** so the car reads a human instruction plus the sensor stream and produces control in real time. Question: *can we build a closed-loop driving system on top of an LLM, steered by language?*"

### Slide 4 — Problem Statement *(~30 s)*
"Why hard? Conventional end-to-end models take **fixed-format inputs** — no free language. Perception-to-text LLM pipelines are **brittle to noise**. And most LLM-driving work is **open-loop** — actions never executed, so cumulative error and interaction go untested. My goal: **closed-loop, end-to-end, language-conditioned**."

### Slide 5 — Objectives & Contributions *(~25 s)*
"Objectives: fuse camera, LiDAR and language into direct control; adapt a **frozen** LLM via small bridging modules; build a language-guided dataset and evaluate closed-loop. Three contributions: the **framework**, a **dataset** of ~64K clips / ~464K instructions, and closed-loop **evaluation** on LangAuto."

### Slide 6 — Related Works *(~20 s)*
"Briefly: end-to-end models like UniAD and InterFuser drive well but can't talk; BEV sensor fusion I reuse; LLMs give reasoning; existing LLM-driving — GPT-Driver, DriveGPT4 — is mostly **open-loop**; and **LangAuto** is the first benchmark driven *only* by language."

### Slide 7 — Dataset: Simulation & Collection *(~35 s)*
"Data comes from **CARLA 0.9.10.1**. *(Point to left figure:)* 21 weather-and-daylight conditions and *(right figure:)* **8 towns** — urban, highway, rural — for generalization. A **rule-based expert** with privileged access drives **~3 million frames** over 2,500 routes, recorded through four RGB cameras plus a focus view and a **64-channel LiDAR**."

### Slide 8 — Dataset: Parsing & Annotation *(~30 s)*
"Frames are parsed into **clips** — one per navigation instruction. Adversarial events get a **notice** at that exact frame, like a passenger warning. Totals: **~64K clips, ~464K instructions**, **56 types**, each phrased 8 ways via ChatGPT — including deliberately **misleading** and **connected** multi-step instructions."

### Slide 9 — Methods: Overall Pipeline *(~45 s)*
"*(Trace left to right.)* The **vision encoder** turns each frame's cameras + LiDAR into visual tokens. A **token reducer** feeds them — interleaved with the tokenized instruction — into a **frozen LLM**, which predicts future **waypoints** and an instruction-completed flag. **PID controllers** convert waypoints to steering, throttle and brake — executed in the simulator, closing the loop. The spine: *sensors → vision encoder → token reducer → frozen LLM → waypoints → PID → control*."

### Slide 10 — Methods: Vision Encoder *(~30 s)*
"*(Point to figure.)* Images: **ResNet** plus a transformer fusing views. LiDAR: **PointPillars** + PointNet forming BEV queries. The **BEV decoder** outputs BEV, waypoint, and traffic-light tokens. Pre-trained on perception tasks, then **frozen** — the ablation shows this is the most important choice."

### Slide 11 — Methods: Language Model Planner *(~35 s)*
"The frozen LLM is the 'brain'. Hundreds of visual tokens per frame are too many, so a **Q-Former** compresses them to **4 per frame**. Adapters predict the **waypoints** and the **completed flag**. Key point: **only the token reducer and adapters are trained** — encoder and LLM stay frozen. Tractable and data-efficient."

### Slide 12 — Methods: Training, Metrics & Benchmark *(~40 s)*
"Two stages: perception pre-training on 3M frames, then instruction finetuning of only the bridges — misleading commands are labeled 'completed' after ~1 second so the model learns to **reject** them; 75% of notices are dropped to avoid over-caution. The headline metric is **Driving Score = Route Completion × Infraction Score**. Evaluation: **LangAuto** — language-only, closed-loop, with length sub-tracks, ~5% misleading instructions, plus **Notice** and **Sequential** tracks."

### Slide 13 — Results: LLM Backbones *(~35 s)*
"*(Point to table.)* A **randomly initialized** 7B model barely drives — DS around 10–20. Every **pre-trained** LLM does far better, and the multi-modal **LLaVA-v1.5** is best everywhere: **36.2, 50.6, 66.5**. The pre-trained prior is essential — you cannot train this from scratch."

### Slide 14 — Results: Notice Handling *(~35 s)*
"Notices help **both backbones**: Infraction Score rises **0.81 to 0.87** for LLaVA, 0.85 to 0.91 for Vicuna, and collisions and red-light violations roughly **halve**. *(Point to figure:)* rejection in action — told 'turn right' on a left-only lane, the model refuses and takes a slower, safe, rule-abiding path."

### Slide 15 — Results: Sequential & Ablations *(~40 s)*
"*(Top table:)* merged multi-step instructions cost only ~2 DS — the **completion flag** tracks sub-instructions well. *(Bottom table:)* ablations: replacing the Q-Former with naive downsampling costs 4.5 DS; removing BEV tokens hurts safety — IS 0.81 to 0.72; and removing **visual pre-training** collapses DS from 36 to **17**. Strong perception is the foundation."

### Slide 16 — Conclusion & Future Work *(~30 s)*
"To conclude: an end-to-end, closed-loop, **language-guided** driving framework — frozen encoder, frozen LLM, small trainable bridges, memory-tractable by design. It follows complex instructions, cuts collisions with notices, handles sequential commands, and rejects misleading ones. Future work: smaller quantized backbones for embedded hardware, an agent that **explains** its decisions, and sim-to-real transfer."

### Slide 17 — Thank You *(~5 s)*
"Thank you — I welcome your questions."

**Total ≈ 7 min 30 s.**

### If you're running over at rehearsal, cut in this order:
1. Slide 6 (Related Works) → one sentence: "Prior end-to-end models can't talk; prior LLM-driving is open-loop; LangAuto fills the benchmark gap." *(saves ~10 s)*
2. Slide 10 (Vision Encoder) → "Standard camera–LiDAR BEV fusion, pre-trained on perception then frozen." *(saves ~20 s)*
3. Slide 4 → skip the brittleness bullet aloud. *(saves ~10 s)*

---

## Part 3 — Numbers to Know Cold

| Item | Value |
|---|---|
| Dataset | **~64K clips / ~464K instructions**, 2–20 s, 56 types × 8 phrasings |
| Raw collection | **~3M frames**, 2.5K routes, 8 towns, 21 conditions |
| Sensors | 4× RGB 800×600 @100° FOV (+focus view), 64-ch LiDAR @10 Hz |
| Token reducer | Q-Former, **M = 4** tokens/frame |
| Best backbone | **LLaVA-v1.5: DS 36.2 / 50.6 / 66.5** (LangAuto/Short/Tiny) |
| Random init | DS 10.7 — pre-training essential |
| Notices | IS **0.81→0.87** (LLaVA), **0.85→0.91** (Vicuna); collisions ~halved |
| Sequential | DS **36.2→34.0** (LLaVA) — moderate drop |
| Ablations | w/o pre-training **36.2→16.9**; w/o Q-Former →31.7; w/o BEV: IS 0.81→0.72 |
| Training choices | sample rate **2**; keep **25%** notice data |
| Benchmark tracks | LangAuto >500 m / Short 150–500 m / Tiny <150 m; misleading ~5%, 1–2 s |
| Metrics | **DS = RC × IS** (headline) |

---

## Part 4 — Anticipated Q&A

**Q1. Why freeze the LLM instead of fine-tuning it?**
Freezing preserves the reasoning learned from massive pre-training and keeps training tractable — no 7B gradients stored. The random-init baseline (DS 10.7 vs 36.2) confirms the prior is what matters. Fine-tuning the whole model would need far more data and memory, and risks catastrophic forgetting.

**Q2. How does the car *reject* a misleading instruction?**
During training, misleading commands are labeled "completed" ~1 s after they appear, so the model learns to stop acting on them and fall back to safe behavior until a valid instruction arrives. Figure 6 shows this: "turn right" on a left-only lane produces a slow, compliant path instead.

**Q3. What does the Q-Former / token reducer do?**
Each frame yields hundreds of visual tokens — too many for the LLM's context over a frame history. M=4 learnable queries cross-attend to compress each frame to 4 tokens. Replacing it with naive 4×4 downsampling drops DS 36.2→31.7, so the *learned* compression preserves more useful information.

**Q4. Why closed-loop instead of open-loop evaluation?**
Open-loop compares predicted actions to an expert but never executes them — it hides cumulative error and temporal inconsistency. Closed-loop runs the agent live in the simulator; it's the only honest test of a driving policy.

**Q5. Explain DS, RC, IS.**
RC = fraction of route distance completed. IS starts at 1.0, multiplied down for each collision/violation. DS = RC × IS — progress and safety in one number; it is the headline metric.

**Q6. Why LiDAR *and* cameras?**
Cameras give dense semantics; LiDAR gives accurate geometry. Removing the BEV (LiDAR-derived) tokens drops IS 0.81→0.72 — geometry is key to spotting obstacles and road layout.

**Q7. How are sequential (multi-step) instructions handled?**
The instruction-completion flag lets the model track which sub-instruction is done and move to the next. On LangAuto-Sequential the DS drop is small (36.2→34.0), showing the mechanism works.

**Q8. Why drop 75% of notice data in training, and keep 25%?**
With all notices, the model over-relies on warnings and becomes over-cautious (100%: DS 49.1); with none, safety collapses (0%: IS 0.68). 25% is the empirically best trade-off (DS 50.6, IS 0.84 on Short).

**Q9. What are the limitations?**
Simulation-only (sim-to-real gap remains); the 7B LLM is heavy for embedded deployment; performance depends strongly on perception pre-training quality. These directly motivate the future-work items.

**Q10. How does your dataset differ from standard driving datasets?**
Standard datasets store sensors + expert waypoints, navigated by sparse GPS goals and discrete commands. Mine adds a language layer: navigation instructions, real-time notices, misleading instructions, and connected multi-step instructions — plus multi-view sensors and broad town/weather coverage.

**Q11. Is this your own model or based on existing work?**
It builds on established components — CARLA, transformer camera/LiDAR fusion (InterFuser-style), a pre-trained LLM, BLIP-2-style token reduction, and the standard PID stack. My contribution is integrating them into a closed-loop, language-conditioned system, building the language-guided dataset, and the closed-loop evaluation and ablations. *(Answer honestly per your program's expectations.)*

**Q12. Could this run on a real car?**
Not yet: the 7B LLM needs more memory than embedded hardware offers, and the model is trained in simulation. Path forward: quantization/distillation to a smaller backbone, then validating perception and control on real sensor data.

**Q13. Why CARLA 0.9.10.1 specifically?**
It's the version used by the CARLA Leaderboard ecosystem and prior end-to-end work (InterFuser, TCP), so routes, scenarios, and infraction scoring are directly comparable.

**Q14. What happens if no instruction is given or instructions conflict?**
The completion flag plus notice channel let it degrade gracefully: after completing (or rejecting) an instruction it reverts to safe default behavior until a valid instruction arrives.

**Q15. Where is the system-implementation detail?** *(folded into the talk)*
Simulation harness = CARLA Leaderboard + ScenarioRunner, reused for sensors/routes/infraction scoring; learning side = vision encoder, frozen-LLM stack, agent glue, data collection; control keeps the proven *sensors → waypoints → PID* spine, with the language layer replacing a single fixed prediction head. Memory is dominated by the 7B LLM — hence the frozen-backbone design.

---

## Part 5 — Delivery Tips

- **Rehearse to ~7½ min** with a timer; under a hard 8-minute cap, examiners notice overruns more than brevity.
- **Lead with the figure** on visual slides (3, 7, 9, 10, 14): let examiners look for 2 seconds, then explain.
- Slide 7 now has **two figures side by side** — sweep left (weather) then right (towns) in one gesture; don't linger.
- Slide 15 has **two stacked tables** — announce: "sequential on top, ablations below" before diving in.
- Keep a pointer ready for the architecture (slide 9) and the results tables (slides 13–15).
- If you blank on a question: restate it, answer the part you know, and it's fine to say "that's a good direction for future work."
- The five numbers that answer 80% of questions: **64K/464K**, **3M frames**, **DS 36.2**, **36.2→16.9 (pre-training)**, **IS 0.81→0.87 (notices)**.
