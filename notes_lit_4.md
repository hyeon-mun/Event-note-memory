# Literature survey 4: memory VLAs Sep-Nov 2026, progress/counting memory, theory (2026-11-27)

Scope: new since notes_lit.md / notes_lit_2.md / notes_lit_3.md. Papers already in those notes (Chameleon,
SimpleMemVLA, RePlanMem-VLA, RoboMME, GMP, uVLA, ReMem-VLA, MemoryVLA/++, SAM2Act, HAMLET, CronusVLA, MemER,
SimpleARM, KEMO, EventVLA, IMPRINT, VPWEM, TFP, FibVLA, BPP, MEM, PTP, etc.) are mentioned only where needed.
Verification: [abs] = arXiv abstract page fetched; [html] = full HTML read (parts); [snip] = search snippet
or secondary source only. All numbers are the authors' own claims.

---------------------------------------------------------------------------------------------------
## 0. Top-line takeaways

1. **No paper reports non-zero VLA numbers on MIKASA's capacity/sequence tasks** (BunchOfColors, SeqOfColors,
   ChainOfColors) or on MIKASA-Robo-VLA beyond the suite paper's own pi0.5 baseline. Every new method paper that
   uses MIKASA still reports only the 5-task subset (SGT, IM, RC3/5/9). The hard half of MIKASA is untouched.
2. **New MIKASA 5-task SOTA claims**: RecallFlow 80.4 (per-task policies, best-checkpoint), M2-WAM 78.8,
   Chameleon 75.1, SimpleMemVLA 74.0, ActMem 73.8. RC9 best is ActMem 67 / M2-WAM 61 / SimpleMemVLA 59-62.
3. **Two papers are close to our method and must be cited/compared**:
   - **UniMem** (2608.22869, v2 Oct 2026): pi0.5 + event classifier on backbone + event *names appended to the
     instruction* (+ keyframes). Text-only memory solves counting (UpDown3Times 93%) where keyframes/video fail.
   - **HeLM** (2611.02660, Nov 2026): VLM high-level writes explicit language memory with factorized event
     detection and event-triggered updates; pi0 low-level. Counting task A1 100%, ordered press A2 87.8%.
   Both include the robot's **own actions/progress as events** (e.g. "picked up", "pressed"), which is what our
   scene-change notes lack -> explains why our notes fail on SeqOfColors/BlinkCount/ShellGame.
4. **"Is Your Robot's Memory Just a Clock?"** (2611.14488): time-indexed memories (FrameSamp, timestamped video)
   learn elapsed-time as a proxy for progress; injected pauses collapse counting success (47->16/50). Event-indexed
   memory recovers ~74% of the gap. Includes a MIKASA BlinkCount probe: pi0.5+64-slot memory 24/50, dropping to
   6/50 when the cue duration is fixed (policy reads cue length, not blink count). Strong theoretical/empirical
   ally for event-based memory.
5. **Theory**: "Minimal Recurrent Behavioral Memory for Imitation under Partial Observability" (2609.25757) gives
   an information-theoretic minimal memory for imitation (behavioral quotient, compatibility classes) and finds
   learned sufficient codes are ~0-2 bits; future-behavior supervision is needed to learn them. BEACON (2609.22730)
   frames raw-history IL failure as state aliasing and conditions on a Bayesian belief.

---------------------------------------------------------------------------------------------------
## 1. New papers (roughly 2026-09 .. 2026-11), memory / non-Markovian VLA

### 1a. Explicit language / event memory (closest to us)

- **UniMem: Unifying Visual and Textual Memory in VLAs for Non-Markovian Tasks** — 2608.22869, v1 2026-08-24,
  v2 2026-10-21, no venue. Osterberg, Wang, Schwager (Stanford). [html]
  pi0.5 (LoRA). MLP event classifier on backbone last-layer latent predicts one event per step from a fixed
  vocabulary (+null); non-null event names are appended to the instruction as text memory; plus keyframe encoder
  for visual memory with caching. Labels from action-signature scripts (LLM-written), event enters memory only
  after its labelled window (prevents leakage).
  Sim (robosuite, 5 custom tasks, N=25): UniMem 93.4 vs fixed-interval video 68.2, text-only 65.4, keyframe-only
  72.6, no memory 29.6. Counting UpDown3Times: text-only 93, keyframe 23, video 16. Spatial PlateRecall: text 20,
  keyframe 96. Hardware: 80.0 vs hierarchical VLM-VLA 43.5. Failure: text memory undercounts when policy
  advances before event is recorded (latency of the write).
  -> Nearly identical interface to ours, but single backbone and events include the agent's own actions. Not MIKASA.

- **HeLM: Hierarchical Explicit Language Memory for Non-Markovian Manipulation** — 2611.02660, 2026-11-02,
  no venue (32 pp). [html]
  Qwen2.5-VL-7B (QLoRA) high-level every 10 low-level steps; pi0 low-level. Two modes sharing weights: detect
  (event name from TaskSpec vocabulary or none) and update (rewrite YAML memory only on event). Working memory
  (intra-episode progress) + episodic context (inter-episode).
  Real, 10 tasks / 56 variants: intra-episode strict success 81.3 (A1 press-N-times 100, A2 press-in-order 87.8)
  vs Keyframe-HLP 29.3, pi0 0. Inter-episode 89.2 vs 16.6. LIBERO-Mem 58.5 vs pi0.5 36.5. Two-stage
  (detect then update) 85.7 vs one-stage 67.7. Limitations: predefined events, discrete only, chunk-level calls
  miss transient events, false-positive detections.
  -> Strongest evidence that event-triggered *language* memory handles counting/order when events include progress.

- **RMR-VLA: Recurrent Memory Reasoning for VLA Models** — 2611.30145, 2026-11-23, no venue. [abs]
  Single VLA infers events from vision, updates a textual task state, grounds a subgoal, then acts; state and
  subgoal carried across steps. Memory decisions are text tokens with exact likelihood -> GRPO from rollout
  reward refines memory while action generation stays deterministic.
  RoboMME 66.46 overall (Reference 79.83); recurrence ~2x over no-recurrence twin; LIBERO-Mem 90.08. Not MIKASA.
  -> RL on the *memory-writing* policy is a natural extension for our VLM note-writer.

- **Where Memory Belongs: Ledger, an Object Ledger for Memory-Augmented VLAs** — 2609.34554, 2026-09-28. [abs]
  pi0.5 with in-policy frame-sampling (short-term) + external readable object ledger (SAM3 tracker + VLM captioner)
  read by an LLM planner at step boundaries. RoboMME 64.3 avg vs 45.9 prior; permanence 86.7, reference 60.7.

- **KeyMemVLA: Subtask-Guided Key Memory** — 2611.32081, 2026-11-24. [abs]
  Predict current subtask first, then actions and a "write keyframe" flag; subtask-end frames supervised as
  keyframes. New KMBench; RMBench-M(n), RoboTwin-MeM. No numbers on abstract page.

- **Towards Neuro-Symbolic Procedural Reasoning for Long-Horizon VLA** — 2609.05369, 2026-09-04, ECCV 2026
  X-Reason workshop (non-archival). [abs] Task graph + procedural memory tracking active step / completed actions.

- **ActMem: From Latent Memory Reasoning to Grounded Robotic Action** — 2611.25461, 2026-11-19. [html]
  Qwen3-VL reads timestamped history video, predicts current subtask; hidden states of the subtask tokens
  ("latent Memory CoT") condition a flow-matching expert, plus gated cross-attention to current view.
  MIKASA 5-task: 95/85/73/49/67 = 73.8 (SimpleMemVLA reproduced 97/76/69/53/62 = 71.4). RoboMemArena TSR 71.1
  (Counting 75.1, Sequence 84.8). Key finding: first vs second pour visual features cos 0.99, memory-CoT states
  0.22; forcing identical subtask text still separates (0.25) -> **count lives in hidden states, not words**;
  text-only subtask conditioning drops TSR 52.3 -> 40.4. Hardest real case: tracking self-generated progress
  (which drawers already inspected), 60%.
  -> Direct counter-evidence to pure-text memory unless text explicitly carries the count.

### 1b. Latent / recurrent / keyframe / token memory

- **EvoMem-VLA: State-Evolution Memory** — 2610.05418, 2026-10-04. [abs] Conditional delta tokens on ordered
  frame pairs (encodes *changes*), task-adaptive routing to a subtask-generation route. RMBench 80.7, RoboMME 82.0,
  real 83.8.
- **Dual-Stream Memory for VLA Policies** — 2610.13262, 2026-10-09. [abs] Gated DeltaNet temporal token trained
  with progress prediction + action-conditioned reconstruction, plus thresholded task-conditioned frame retriever,
  on pi0.5. RoboMME 49.22 vs FrameSamp+Modul 44.51; real 62.5 vs 37.5, biggest gains on repeated-action tasks.
  Fails on cup swaps (identity tracking unresolved).
- **LTM: Latent Transition In-Context Memory** — 2610.21362, 2026-10-15. [abs] Frozen latent-action encoder turns
  each consecutive-frame transition into one memory token on pi0.5 (LTM-pi), causal KV cache. RoboMME 58.54;
  10x demos 57.67 -> 87.50; 200-token budget 84.0; real counting 11.25 -> 82.50; LIBERO-Mem 80.5.
- **Mem4Act** — 2610.22323, 2026-10-15. [abs] Fixed-size multi-granularity latent memory, QA supervision +
  keyframe DINO reconstruction, memory-first two-stage training. RoboMME 49.88, RMBench 61.0, real 81.5.
- **ReCAT: Remember, Count, and Time** — 2609.35200, 2026-09-28 (Lioutikov group). [abs] Mamba-2 + 1 causal
  attention memory, flow-matching decoder cross-attending current+history. **Additive updates best for counting and
  timing; delta-rule best for spatial recall.** LIBERO 95.3, RMBench 62.4, real (recall/count/timing) 66.7 vs 8.3.
- **ActMem-VLA: Action-History Memory with Dual-Expert Denoising** — 2609.37307, 2026-09-29. [abs] Mamba encoder
  of *executed-action history* + PreAction Expert steering early denoising of a frozen VLA. LIBERO-Mem 80.8 vs
  pi0.5 65.2. -> Explicit memory of own actions.
- **Workspace Models** — 2609.20820, 2026-09-17 (Agrawal, Simchowitz). [snip] VLM-labelled salient patches supervise
  a lightweight recurrent "workspace token"; replaces observations for Diffusion Policy; ~91.5 vs keyframe 66.8.
- **CondenseVLA** — 2610.25927, NeurIPS 2026. [abs] Slot-token condensation of bounded multi-frame history;
  RMBench 21.6 only -> finite window limits.
- **M2-WAM** — 2611.33710, 2026-11-25. [html] Fast-WAM + FIFO short-term visual KV and executed-action prefixes,
  evicted to gated-delta long-term associative state. MIKASA 98/91/81/63/61 = 78.8; RMBench 65.78
  (PressButton counting only 18). Ablation: full-history memory 59.8 < bounded 78.8.
- **RecallFlow** — 2611.23731, 2026-11-18. [html] Episodic memory builds the *source distribution* of a flow
  policy (recall slots relocalized in current view -> Gaussian mixture anchors). MIKASA 100/87.3/100/78.3/36.3 =
  80.4+-1.1 (3 seeds). Own suite includes CountSwing and NoRepeat (touch each container once).
- **RM-WAM** — 2610.15305, 2026-10-11. [abs] Counterfactual estimate of memory utility gates memory injection.
- **MemoryWAM** 2606.20562 (RMBench 83.0), **HiMem-WAM** 2606.10363, **MaP-WAM** 2609.11561 (RMBench 83.3) [snip].
- **RB-VLA: Recursive Belief VLA** — 2602.20659, IROS 2026. [abs] Self-supervised action-conditioned belief state
  conditions a diffusion policy; belief module 32.5 -> 77.5 success.
- **HALO** — 2606.25136, RSS 2026. [snip] VLM-prior-steered sparse attention retrieval over minutes of history.
- **HiMEM** 2611.09355 [snip only; 3D scenes, consolidation/pruning].

### 1c. Diagnostics / analysis

- **Is Your Robot's Memory Just a Clock? Temporal Shortcuts in Memory-Augmented VLA Policies** — 2611.14488,
  2026-11-10, Zhang & An. [html]
  RoboMME PickXtimes / SwingXtimes: pauses/fidgets collapse released FrameSamp-Modul 47->16, 44->10 of 50.
  Elapsed time predicts count with 89%/80% accuracy in demos. Removing time encoding doesn't fix it (null
  frames still occupy slots). Training with injected pauses hurts. **Event-indexed memory** (collapse stretches
  that return to a seen state) at test time: pooled 111 -> 248 vs 295 hidden (~74% of gap). Text sub-goal
  baseline unaffected by pauses on PickXtimes (46->48) but at floor on SwingXtimes (1/50).
  MIKASA BlinkCount (App. J): pi0.5 + 64 memory slots 24/50; with cue duration fixed at 50 steps 6/50 -> reads
  cue duration, not blinks.
- **Memory That Changes Action Is Not Memory That Guides It** — 2609.27247 (already noted earlier).
- **Physical Time as a Missing Dimension of Robot Policy Memory Dynamics (TFP)** — 2610.20524. [abs]
- **Register-Routed Delayed Fusion** — 2610.02813. [abs] Copycat/shortcut via proprio tokens; architectural fix.
- **How Should VLAs Use Proprioceptive State?** — 2608.03052. [abs/snip] short state history helps, long raw hurts.

---------------------------------------------------------------------------------------------------
## 2. MIKASA numbers by paper and protocol

### 2a. Standard MIKASA-Robo 5-task subset (SGT, IM, RC3, RC5, RC9), success %

| Method (arXiv) | SGT | IM | RC3 | RC5 | RC9 | Avg | Protocol notes |
|---|---|---|---|---|---|---|---|
| pi0 (2502.10550) | 33 | 42 | 35 | 22 | 15 | 29.4 | original suite VLA table |
| MemoryVLA (2508.19236) | 88 | 24 | 44 | 30 | 20 | 41.2 | 250 demo, joint 5-task, best val ckpt |
| MemoryVLA++ (2606.09827) | 97 | 40 | 50 | 19 | 16 | 44.4 | same |
| GMP (2604.18933) | 98 | 83 | 80 | 61 | 17 | 67.8 | per-task, non-VLA, best ckpt |
| SimpleMemVLA (2609.05533) | 99 | 83 | 71 | 58 | 59 | 74.0 | one model per suite, 100 seeds |
| SimpleMemVLA (repro in ActMem) | 97 | 76 | 69 | 53 | 62 | 71.4 | official ckpt re-run |
| Chameleon (2603.24576) | 96.7 | 58.9 | 94.4 | 72.2 | 53.3 | 75.1 | joint |
| **ActMem** (2611.25461) | 95 | 85 | 73 | 49 | 67 | 73.8 | one model, 3 s @20fps history, 100 trials |
| **M2-WAM** (2611.33710) | 98 | 91 | 81 | 63 | 61 | 78.8 | 100 eps; demos/joint/ckpt not stated |
| **RecallFlow** (2611.23731) | 100 | 87.3 | 100 | 78.3 | 36.3 | 80.4+-1.1 | per-task, 250 demo, best-of ckpt on same 100 eps, 3 seeds |
| FibVLA (2607.29596) | - | - | - | - | - | 46.5 | (earlier notes) |

Caveat: almost all use best-checkpoint selection on the evaluation episodes; per-task vs joint differs.

### 2b. MIKASA-Robo-VLA (2610.00604) and other MIKASA tasks

| Paper | Task(s) | Method | Success | Protocol |
|---|---|---|---|---|
| 2610.00604 | 14-task mean | pi0.5 current frame only | 0.211+-0.044 | 250 demo/task, 20 eps, chunk 8 open-loop, 1 ckpt |
| 2610.00604 | BunchOfColors3-Long / ChainOfColors3-Long | pi0.5 | 0.000 / 0.000 | same |
| 2610.00604 | RC5 / RC5-Long / RememberShape5 | pi0.5 | 0.25 / 0.30 / 0.05 | same |
| 2610.00604 | ShellGameShuffleColorLampTouch-Long / TakeItBack | pi0.5 | 0.35 / 0.50 | same |
| 2610.00604 | TraceShapeSeqEasy (Long) / GatherAndRecall3 | pi0.5 | 0.05 / 0.15 | same |
| 2611.14488 App. J | BlinkCount | pi0.5 + 64-slot memory | 24/50 (6/50 with fixed cue duration) | exploratory |
| 2502.10550 | Bunch/Seq/ChainOfColors | RATE/DT/BC/CQL/DP offline | 0 | 1000 demos |
| (uVLA, earlier notes) | TakeItBack | OpenVLA-OFT +/- uVLA | 0.83 -> 0.98 | its own protocol |

No other paper found with numbers on SeqOfColors, ChainOfColors, BunchOfColors, BlinkCount (besides above),
ShellGame variants other than SGT, or TimedTransfer/Delay tasks.

### 2c. Other memory benchmarks (for positioning)

RoboMME (16 tasks, oracle GT subgoal 84.1): SimpleMemVLA 88.3 (v-later claim), EvoMem 82.0, RMR-VLA 66.46,
Ledger 64.3, SimpleARM 67.2, LTM 58.54, Mem4Act 49.88, Dual-Stream 49.22, FrameSamp+Modul 44.5.
RMBench (9 tasks): SimpleMemVLA 94.0, MaP-WAM 83.3, MemoryWAM 83.0, EvoMem 80.7, M2-WAM 65.78, ReCAT 62.4,
Mem4Act 61.0, Mem-0 42.0, CondenseVLA 21.6; PressButton (counting) stays low (M2-WAM 18, Mem-0 0).
RoboMemArena: ActMem TSR 71.1, SimpleMemVLA 63.6, FrameSamp+Modul 46.2.
LIBERO-Mem: RMR-VLA 90.08, ActMem-VLA 80.8, LTM 80.5, HeLM 58.5, pi0.5 36.5-65.2 (varies by paper).

---------------------------------------------------------------------------------------------------
## 3. Theory of memory in imitation learning

- **Minimal Recurrent Behavioral Memory for Imitation under Partial Observability** — 2609.25757, 2026-09-22,
  cs.LG. [abs] Minimal memory = conditional entropy of the expert's behavioral quotient + distinctions future
  observations won't recover in time; compatibility-relation characterization (exact under transitivity; entropy
  minimization otherwise); "sole-carrier" protocol. Learned sufficient codes ~0-2 bits even with 512 hidden modes;
  event-agnostic future-behavior supervision makes them learnable (pixel: sufficient seeds 0/8 -> 6/8, success
  0.08 -> 0.57). -> Directly supports "a few discrete event tokens are sufficient" if they capture the behavioral
  quotient (e.g. count, which cubes already touched).
- **BEACON** — 2609.22730 (Kroemer group). [abs] Raw-history IL suffers state aliasing; condition diffusion policy
  on compact Bayesian belief (MAP + uncertainty); approaches privileged-state upper bound.
- **Belief-State Engine** — 2609.10036 [snip]: external belief module makes LLM agent a Markov policy on belief MDP.
- **RB-VLA** 2602.20659 (IROS 2026): self-supervised recursive belief for VLA.
- Classic: copycat (Wen et al. 2010.14876, NeurIPS 2020), causal confusion (de Haan 1905.11979), residual action
  prediction 2207.09705, Gangwani et al. 2020 belief representations for IL in POMDPs, latent sufficient
  statistic IL 2309.17371, Scalable Causal IL 2607.17003, causal IL under confounding 2502.07656.
- Temporal-shortcut paper 2611.14488 is effectively a new instance of causal confusion: time is a spurious
  correlate of progress in demos (no idle stretches), so BC on time-indexed history learns the clock.

---------------------------------------------------------------------------------------------------
## 4. Venues and deadlines (as of 2026-11-27)

Where the surveyed work landed: RoboMME ICML 2026 oral; MIKASA-Robo ICLR 2026; MemoryVLA ICLR 2026;
MemER ICLR 2026; CondenseVLA NeurIPS 2026; HALO RSS 2026; RB-VLA IROS 2026; MIKASA-Robo-VLA RoboPAD workshop;
TEMPO CoRL 2026 oral [snip]. Most Sep-Nov 2026 arXiv papers list no venue (likely ICLR 2027 submissions,
deadline was Sep 2026; ICRA 2027 deadline was 15 Sep 2026; CoRL 2026 already held).

Upcoming:
| Venue | Deadline | Notes |
|---|---|---|
| RSS 2027 (Athens, Jul 6-11) | **Extended abstract Dec 4, 2026 AoE** | two-stage: Stage-1 decision Feb 5, rebuttal Feb 12, Stage-2 Feb 26, final paper Apr 16, accept Apr 30 (official site) |
| ICML 2027 (Rio, Aug 2-4) | abstract Jan 14, 2027; **full paper Jan 22, 2027 AoE** | official dates page |
| IROS 2027 (Florence, ~Sep 27-Oct 1) | **Mar 1, 2027** (trackers; confirm) | |
| CoRL 2027 | ~late May 2027 (tracker estimate May 28; not announced) | |
| ICLR 2027 / ICRA 2027 | passed (Sep 2026) | ICLR reviews public Nov 2026 |

---------------------------------------------------------------------------------------------------
## 5. Open gaps (what is not done well)

1. **Hard half of MIKASA is unreported.** Seq/Chain/BunchOfColors, BlinkCount, ShellGame variants, TimedTransfer,
   Delay: no memory-VLA paper reports them; MIKASA-Robo-VLA has only the memoryless pi0.5 baseline. The 5-task
   subset is saturating (80%). Any principled result on the progress/counting tasks is novel territory.
2. **Memory of the agent's own progress.** Scene-change notes miss self-generated events ("touched red",
   "pressed button #2"). UniMem/HeLM/ActMem-VLA/M2-WAM all include executed actions or action-signature events;
   ActMem says self-progress tracking is its hardest case. Our fix: emit action-grounded events (contact/press/
   touch detected from proprio + gripper + scene) and keep a structured counter/set, not free text.
3. **Temporal shortcuts / clock-reading.** Time-indexed memories count time, not events (2611.14488), and on
   BlinkCount the policy reads cue duration. Event-indexed memory is the fix -> our event notes are by construction
   time-invariant; we can run the null-event (pause/fidget) probe and the fixed-cue-duration BlinkCount probe as
   a cheap, strong diagnostic that time-indexed baselines (SimpleMemVLA-style video, FrameSamp) fail.
4. **Text vs latent for counts.** ActMem finds count lives in hidden states, not words; UniMem finds text-only
   memory is the best counter. Resolution: text works when it is an *explicit sufficient statistic* (list of
   events / integer count), fails when it's a description of the current subtask. Nobody has tested this cleanly.
5. **Write latency / missed events.** UniMem undercounting, HeLM chunk-level misses: event detection must run
   per-step or on change, not per chunk; open-loop chunking (MIKASA-Robo-VLA: up to 0.65 swing) interacts.
6. **Learning what to remember.** HeLM/UniMem need predefined event vocabularies. RMR-VLA's GRPO over textual
   memory decisions is the first step toward learned writes from reward.

## 6. Theoretical framings to make the method principled

A. **Event memory as a (minimal) sufficient statistic of history for the expert policy.** For MIKASA tasks the
   expert's action depends on history only via a small discrete variable z_t (cue identity; set of touched cubes;
   index into sequence; blink count; elapsed delay). Define memory m_t = f(events_{<=t}); show
   I(a*_t ; h_t | o_t, m_t) = 0 (sufficiency) with H(m_t) = O(log K) bits, matching 2609.25757's minimal behavioral
   memory. Text notes are one encoding of m_t; the claim to prove/measure is sufficiency + minimality, which we
   can certify empirically with probes (decode z_t from notes) and by a sole-carrier test (policy with notes and
   no frames).
B. **Copycat / causal confusion and why event memory avoids it.** History-conditioned BC can predict a*_t from
   correlates of a_{t-1} or elapsed t (both available in raw history, both nearly sufficient on demos, both fail
   under deployment shift such as pauses). Event memory m_t changes only on task-relevant state transitions, so it
   (i) carries no fine-grained previous-action information (blocks copycat), (ii) is invariant to time
   re-parameterization (blocks the clock shortcut of 2611.14488), and (iii) is a function of the latent task
   state, so under the demo distribution and deployment it has the same conditional p(a*|o,m). This gives a
   clean invariance argument: memory should be a function of the event sequence, invariant to time-warping and
   null events.
C. **Predictive-state / information-bottleneck view.** Learn or select m_t to minimize I(m_t; h_t) subject to
   predicting future expert behavior (future-behavior supervision, 2609.25757) -- an IB on history with
   behavioral, not observational, target. Event-triggered text is a hand-designed IB solution; a learned variant
   (classifier over event vocabulary trained with future-action prediction, as UniMem/Dual-Stream do with
   progress prediction) is the principled extension. Belief-state framing (BEACON, RB-VLA): for ShellGame the
   belief is over cup-ball assignment, updated by swap events -> natural fit for event memory with a tracker.

## 7. Suggested baselines / citations to add
UniMem, HeLM, RMR-VLA, ActMem, M2-WAM, RecallFlow, 2611.14488 (temporal shortcut), 2609.25757 (minimal memory),
ReCAT (additive vs delta updates for counting), ActMem-VLA (action-history), LTM, EvoMem, Ledger, BEACON.

Sources (fetched): arxiv.org/abs|html of 2608.22869, 2611.02660, 2611.30145, 2611.25461, 2611.33710, 2611.23731,
2611.14488, 2609.25757, 2609.22730, 2610.05418, 2610.13262, 2610.21362, 2610.22323, 2609.35200, 2609.37307,
2609.34554, 2611.32081, 2609.05369, 2610.25927, 2610.15305, 2602.20659, 2610.02813, 2608.03052, 2610.20524,
2610.00604; github.com/Liam816/MoMem-VLA; icml.cc/Conferences/2027/Dates; roboticsconference.org.
