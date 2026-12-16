# Literature review guide: adaptive traffic signal timing

This guide connects 12 published papers to the CSC-754 project. IEEE-style citation numbers are used provisionally; renumber them by first appearance when integrating this material into the complete report. These are selected foundational and closely related works, rather than an exhaustive review of the newest literature.

## 1. Project scope to use in the report

The project uses tabular Q-learning to select among three signal timing plans at a single four-way intersection in SUMO. Each decision controls one complete 100-second cycle. Observations summarize incoming queues over the preceding cycle, and the reward is the negative cycle-average total incoming queue. Evaluation compares the learned policy with a fixed-time balanced plan using matched traffic scenarios and seeds.

Keep the experiment versions distinct:

- The original implementation uses three queue categories per approach, giving an 81-by-3 Q-table. Its experiment history includes 200-, 400-, and 600-episode checkpoints.
- The newer `train_multidemand.py` experiment uses four categories per approach, giving a 256-by-3 Q-table, and trains across 1200, 2400, and 3600 vehicles/hour with balanced, N/S-heavy, and E/W-heavy patterns. Its documentation separates training, validation, and reserved test scenarios.

Choose the version that supplies your report's main results, or explicitly describe the newer version as an extension. The newer experiment's settings were marked `running` when inspected, despite recording 360 training episodes completed. Check its final status and generated result files before describing its full evaluation as completed.

## 2. Twelve papers and how to use each

| Ref. | Paper and source | Connection to this project | Where and how to include it |
| --- | --- | --- | --- |
| [1] | H. Wei et al., **Recent Advances in Reinforcement Learning for Traffic Signal Control: A Survey of Models and Evaluation** (2021). [Author copy](https://jhc.sjtu.edu.cn/~gjzheng/paper/kddEN2021/kddEN2021_paper.pdf), [DOI](https://doi.org/10.1145/3447556.3447565). | Surveys RL formulations, simulation environments, and evaluation settings. Background source rather than a competing controller. | Introduction and Related Work: introduce the field and organize the discussion around states, actions, rewards, and evaluation. |
| [2] | B. Abdulhai, R. Pringle, and G. J. Karakoulas, **Reinforcement Learning for True Adaptive Traffic Signal Control** (2003). [Publisher](https://ascelibrary.com/doi/10.1061/%28ASCE%290733-947X%282003%29129%3A3%28278%29). | An early application of Q-learning to an isolated signalized intersection. Particularly close to the project's basic learning problem. | Related Work: establish the historical basis for learning signal decisions from traffic feedback. Distinguish its phasing and demand assumptions from yours. |
| [3] | J. Jin and X. Ma, **Adaptive Group-based Signal Control by Reinforcement Learning** (2015). [Paper](https://www.sciencedirect.com/science/article/pii/S2352146515002574), [DOI](https://doi.org/10.1016/j.trpro.2015.09.070). | Tests Q-learning and SARSA at a four-legged intersection in SUMO against group-based fixed-time control. One of the closest experimental matches. | Related Work and experimental design: discuss the shared simulation-based comparison. Its signal-group agents and flexible phasing differ from your single agent choosing three complete timing plans. |
| [4] | W. Genders and S. Razavi, **Evaluating reinforcement learning state representations for adaptive traffic signal control** (2018). [Paper](https://www.sciencedirect.com/science/article/pii/S1877050918303582), [DOI](https://doi.org/10.1016/j.procs.2018.04.008). | Compares three observation resolutions with an actor-critic controller. In its experiments, low-resolution observations performed similarly to richer observations. | Methodology and Discussion: motivate investigating compact queue observations. The study does not validate your particular bin thresholds or establish that discretization is always sufficient. |
| [5] | L. Li, Y. Lv, and F.-Y. Wang, **Traffic Signal Timing via Deep Reinforcement Learning** (2016). [Full text](https://www.ieee-jas.com/fileZDHXBEN/journal/article/zdhxbywb/2016/3/HTML/20160303.htm), [DOI](https://doi.org/10.1109/JAS.2016.7508798). | Uses a deep neural network to approximate the Q-function for traffic signal timing. Shares the state-action-reward formulation. | Related Work: explain the difference between your explicit Q-table and neural function approximation. Present deep RL as a possible extension when the observation/action space grows. |
| [6] | H. Wei, G. Zheng, H. Yao, and Z. Li, **IntelliLight: A Reinforcement Learning Approach for Intelligent Traffic Light Control** (2018). [Author copy](https://faculty.ist.psu.edu/jessieli/Publications/2018-KDD-IntelliLight.pdf), [DOI](https://doi.org/10.1145/3219819.3220096). | Studies deep RL at an intersection, with richer observations and analysis of learned signal behavior. Its action is to keep or change a phase. | Related Work and Discussion: compare state/action design and analyze when your policy selects N/S or E/W priority. Its waiting-time feature resets when a vehicle moves, so do not equate it with your cumulative vehicle waiting-time metric. |
| [7] | H. Wei et al., **PressLight: Learning Max Pressure Control for Signalized Intersections in Arterial Network** (2019). [Author copy](https://jhc.sjtu.edu.cn/~gjzheng/paper/kdd2019_presslight/kdd2019_presslight_paper.pdf), [DOI](https://doi.org/10.1145/3292500.3330949). | Connects RL state/reward design with traffic pressure. Relevant to the project's queue-based objective, but pressure uses different information and is a different objective. | Methodology and limitations: explain your queue penalty and discuss pressure-based reward or max-pressure control as future comparisons. Do not claim your queue reward inherits PressLight's theoretical justification. |
| [8] | I. Arel, C. Liu, T. Urbanik, and A. G. Kohls, **Reinforcement learning-based multi-agent system for network traffic signal control** (2010). [Publisher-hosted paper](https://www.theiet.org/media/11286/reinforcement-learning-based-multi-agent-system-for-network-traffic-signal-control.pdf), [DOI](https://doi.org/10.1049/iet-its.2009.0070). | Uses Q-learning with neural value approximation in a five-intersection setting, incorporating neighboring traffic information. | Related Work and Future Work: explain what changes when extending an isolated controller to a network. Your current study does not evaluate coordination or cross-blocking between intersections. |
| [9] | S. El-Tantawy, B. Abdulhai, and H. Abdelgawad, **Multiagent Reinforcement Learning for Integrated Network of Adaptive Traffic Signal Controllers (MARLIN-ATSC): Methodology and Large-Scale Application on Downtown Toronto** (2013). [Publisher](https://ieeexplore.ieee.org/document/6502719/), [DOI](https://doi.org/10.1109/TITS.2013.2255286). | Compares independent and coordinated learning on a simulated 59-intersection Toronto network. | Related Work and Future Work: situate your single-intersection model within network-control research. Describe the Toronto application as simulation, and avoid transferring its reported savings to your experiment. |
| [10] | H. Wei et al., **CoLight: Learning Network-level Cooperation for Traffic Signal Control** (2019). [Paper](https://arxiv.org/abs/1905.05717), [DOI](https://doi.org/10.1145/3357384.3357902). | Uses graph attention to learn communication among intersection controllers. It addresses cooperation beyond your current scope. | Future Work: propose coordinated control if the network is expanded. CoLight's experiments use CityFlow; citing it does not imply your SUMO project implements the same framework. |
| [11] | P. Alvarez Lopez et al., **Microscopic Traffic Simulation using SUMO** (2018). [DLR repository](https://elib.dlr.de/127994/), [DOI](https://doi.org/10.1109/ITSC.2018.8569938). | Describes the simulator underlying your experiments. A simulation-method reference rather than an RL controller. | Simulation Environment: cite SUMO when introducing vehicle-level simulation, then specify your actual software version, network, demand generation, and control interface. |
| [12] | J. Ault and G. Sharon, **Reinforcement Learning Benchmarks for Traffic Signal Control** (2021). [Official proceedings](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/f0935e4cd5920aa6c7c996a5ee53a70f-Abstract-round1.html). | Introduces RESCO and demonstrates that controller rankings depend on sensing and intersection layouts. | Evaluation and limitations: motivate controlled comparisons and cautious generalization. Your custom experiment is not a RESCO benchmark unless you actually implement its tasks and protocol. |

Suggested reading order: [3], [2], [4], [12], [6], [7], followed by the broader context papers.

## 3. Draft Related Work text

The following text can be adapted into a Related Work section after the Introduction. Verify details in the papers before submitting and retain citations when paraphrasing.

### Learning-based traffic signal timing

Reinforcement learning formulates traffic signal control as a sequence of decisions based on observed traffic conditions and feedback from the resulting traffic performance. Wei et al. [1] review the main RL approaches and the simulation settings used to evaluate them. Abdulhai et al. [2] provide an early application of Q-learning to adaptive control at an isolated intersection. Jin and Ma [3] evaluate Q-learning and SARSA in SUMO at a four-legged intersection and compare them with group-based fixed-time control. These studies provide relevant precedents for the present comparison between learned signal timing and a fixed-time baseline. The present controller selects one of three complete timing plans at each cycle boundary, whereas Jin and Ma formulate control around individual signal groups.

### State, action, and reward design

The observation available to the controller affects both the information it can use and the size of the learning problem. Genders and Razavi [4] compare traffic-state representations of different resolutions and find similar performance for several representations in their experimental setting. Their findings motivate investigating compact observations, while leaving the suitability of this project's queue categories to empirical evaluation. Li et al. [5] use deep neural networks to approximate action values, and IntelliLight [6] combines richer traffic observations with analysis of learned control behavior. The present project instead uses a tabular representation and a small action set to make the relationship between observed queues and selected timing plans inspectable. PressLight [7] connects state and reward design to max-pressure control. Its approach provides a useful comparison for the present negative-queue reward, although minimizing incoming queues is not equivalent to optimizing traffic pressure.

### From isolated intersections to coordinated networks

Arel et al. [8] incorporate information from neighboring intersections into an RL-based network controller. MARLIN-ATSC [9] evaluates independent and coordinated intersection controllers in a simulated Toronto network. CoLight [10] uses graph attention to learn communication among controllers. These studies show how the research problem expands when neighboring signals influence one another. The present study focuses on one intersection and therefore does not assess network coordination. Extending the road network would require additional observations and an explicit approach to interactions between intersection controllers.

### Simulation and evaluation

SUMO provides the microscopic traffic simulation environment used in this project [11]. The RESCO benchmark study [12] highlights the influence of sensing assumptions and intersection geometry on the relative performance of RL controllers. This motivates reporting the network, observation definition, demand scenarios, and baseline explicitly. In the present project, controller comparisons use matched demand cases and simulation seeds. Learning is disabled during evaluation, and validation scenarios are distinguished from reserved test scenarios. Queue counts, cumulative waiting time, maximum individual waiting time, and completed trips are reported as separate quantities. Findings are interpreted within the tested synthetic traffic conditions.

## 4. Where the citations belong in the complete report

| Report section | Suggested use |
| --- | --- |
| Introduction | Use [1] to introduce RL traffic control and [2], [3] as examples of prior approaches. State your precise question: under the tested demands, how does a compact tabular policy compare with the chosen fixed-time plan? |
| Related Work | Group the papers by the four themes in the draft above. Explain similarities and differences instead of listing 12 unrelated summaries. |
| Methodology | Use [4]-[7] to discuss alternative state, action, and reward choices. Identify your queue bins, cycle duration, three timing plans, and reward as your actual implementation choices; citations alone do not validate them. |
| Simulation Environment | Cite [11]. Specify SUMO version, TraCI or libsumo as applicable, 3600-second episodes, empty initial network, turning shares, demand schedules, and teleport settings. |
| Experimental Design | Use [12] to motivate explicit assumptions and comparable baselines. Document your own pairing, checkpoint-selection rule, train/validation/test separation, and metric definitions. |
| Results and Discussion | Use your own CSVs for numerical results. Discuss state-information limits with [4], policy behavior with [6], and alternative objectives with [7]. Do not compare percentage savings across different papers as if they came from matched experiments. |
| Limitations and Future Work | Discuss a stronger actuated or max-pressure baseline, alternative rewards [7], and network coordination [8]-[10]. Describe unimplemented extensions as future work. |
| References | Include each cited work once with complete bibliographic information. Use the accompanying BibTeX file for LaTeX or import it into a reference manager. |

Suggested contribution statement:

> This project implements and evaluates a compact tabular Q-learning controller for cycle-based timing-plan selection at a single SUMO intersection. Its contribution is a reproducible comparison with a fixed-time controller under specified traffic demands, using queue, waiting-time, and throughput measures. The study examines the conditions under which the learned policy helps and the limitations of its observation and action representations.

This is an implementation and evaluation contribution. Q-learning traffic control, queue observations, and SUMO evaluation already exist in the literature.

## 5. Reporting details specific to this repository

- Match the Q-table size to the experiment: 81 states in the original model, 256 in the newer mixed-demand model. Avoid combining their thresholds or results without identifying the version.
- Define average queue as the time-average total stopped incoming vehicles across all approaches. It is measured in vehicles, rather than seconds or vehicles per approach.
- Define the project's waiting-time metric as cumulative stopped time per departed vehicle, including unfinished departed trips. It excludes insertion delay and vehicles that never entered. Report not-departed and unfinished demand alongside it at higher demand levels.
- State whether the fixed-time baseline was optimized for each demand. The balanced baseline in this repository alone does not establish superiority over all fixed-time or adaptive controllers.
- Separate validation used for checkpoint selection from an independent final test. Prepared test scenarios do not constitute completed tests.
- Distinguish the legacy 4800-vehicles/hour experiment, whose recorded results include automatic teleport recovery, from the newer mixed-demand experiment with recovery disabled.
- Use the same metric definitions, measurement window, and aggregation rules across the controller results you compare. Claims of statistical significance require a suitable analysis; training curves alone do not establish improvement over the baseline.

## 6. Reference list

[1] H. Wei, G. Zheng, V. Gayah, and Z. Li, “Recent Advances in Reinforcement Learning for Traffic Signal Control: A Survey of Models and Evaluation,” *ACM SIGKDD Explorations Newsletter*, vol. 22, no. 2, pp. 12-18, 2021. [DOI](https://doi.org/10.1145/3447556.3447565).

[2] B. Abdulhai, R. Pringle, and G. J. Karakoulas, “Reinforcement Learning for True Adaptive Traffic Signal Control,” *Journal of Transportation Engineering*, vol. 129, no. 3, pp. 278-285, 2003. [DOI](https://doi.org/10.1061/(ASCE)0733-947X(2003)129:3(278)).

[3] J. Jin and X. Ma, “Adaptive Group-based Signal Control by Reinforcement Learning,” *Transportation Research Procedia*, vol. 10, pp. 207-216, 2015. [DOI](https://doi.org/10.1016/j.trpro.2015.09.070).

[4] W. Genders and S. Razavi, “Evaluating reinforcement learning state representations for adaptive traffic signal control,” *Procedia Computer Science*, vol. 130, pp. 26-33, 2018. [DOI](https://doi.org/10.1016/j.procs.2018.04.008).

[5] L. Li, Y. Lv, and F.-Y. Wang, “Traffic Signal Timing via Deep Reinforcement Learning,” *IEEE/CAA Journal of Automatica Sinica*, vol. 3, no. 3, pp. 247-254, 2016. [DOI](https://doi.org/10.1109/JAS.2016.7508798).

[6] H. Wei, G. Zheng, H. Yao, and Z. Li, “IntelliLight: A Reinforcement Learning Approach for Intelligent Traffic Light Control,” in *Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, pp. 2496-2505, 2018. [DOI](https://doi.org/10.1145/3219819.3220096).

[7] H. Wei, C. Chen, G. Zheng, K. Wu, K. Xu, V. Gayah, and Z. Li, “PressLight: Learning Max Pressure Control for Signalized Intersections in Arterial Network,” in *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, 2019. [DOI](https://doi.org/10.1145/3292500.3330949).

[8] I. Arel, C. Liu, T. Urbanik, and A. G. Kohls, “Reinforcement learning-based multi-agent system for network traffic signal control,” *IET Intelligent Transport Systems*, vol. 4, no. 2, pp. 128-135, 2010. [DOI](https://doi.org/10.1049/iet-its.2009.0070).

[9] S. El-Tantawy, B. Abdulhai, and H. Abdelgawad, “Multiagent Reinforcement Learning for Integrated Network of Adaptive Traffic Signal Controllers (MARLIN-ATSC): Methodology and Large-Scale Application on Downtown Toronto,” *IEEE Transactions on Intelligent Transportation Systems*, vol. 14, no. 3, pp. 1140-1150, 2013. [DOI](https://doi.org/10.1109/TITS.2013.2255286).

[10] H. Wei, N. Xu, H. Zhang, G. Zheng, X. Zang, C. Chen, W. Zhang, Y. Zhu, K. Xu, and Z. Li, “CoLight: Learning Network-level Cooperation for Traffic Signal Control,” in *Proceedings of the 28th ACM International Conference on Information and Knowledge Management*, pp. 1913-1922, 2019. [DOI](https://doi.org/10.1145/3357384.3357902).

[11] P. Alvarez Lopez, M. Behrisch, L. Bieker-Walz, J. Erdmann, Y.-P. Flötteröd, R. Hilbrich, L. Lücken, J. Rummel, P. Wagner, and E. Wießner, “Microscopic Traffic Simulation using SUMO,” in *2018 21st International Conference on Intelligent Transportation Systems (ITSC)*, pp. 2575-2582, 2018. [DOI](https://doi.org/10.1109/ITSC.2018.8569938).

[12] J. Ault and G. Sharon, “Reinforcement Learning Benchmarks for Traffic Signal Control,” in *Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks*, vol. 1, 2021. [Official proceedings](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/f0935e4cd5920aa6c7c996a5ee53a70f-Abstract-round1.html).

Bibliographic note: [1] is sometimes indexed under its December 2020 issue date; 2021 here follows its online publication date. The SUMO repository entry for [11] contains an inconsistent proceedings-year label; the cited 2018 title/year follows the paper and DOI.
