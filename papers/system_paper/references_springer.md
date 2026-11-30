# The reference lists in the Springer Nature basic style

The drafts keep their lists in the form they were written and checked in. The Journal of
Supercomputing asks for the Springer basic form (names without periods, the year in parentheses,
`volume(issue):pages`, the DOI as a link, no closing period), so `md_to_acm.py --springer` sets
the lists below in place of the drafts' own. The converter refuses to build unless each entry here
has the number, the first author's surname and exactly the DOIs, arXiv identifiers and addresses of
the draft's entry with that number: an entry edited in one place and not the other stops the build.
Journal names are abbreviated only where the standard abbreviation is certain.

## Main

[1] Tobita H (2026) Feasibility without preference: what the quantum approximate optimization
algorithm contributes at a dominant penalty weight. Manuscript and reproduction package, version
1.2. Zenodo. doi:10.5281/zenodo.24032941

[2] Weder B, Barzen J, Leymann F, Salm M, Wild K (2021) QProv: A provenance system for quantum
computing. IET Quantum Communication 2(4):171–181. doi:10.1049/qtc2.12012

[3] Gamage M, Kinanen O, Muff J, Stirbu V (2025) Enhancing quantum software development process
with experiment tracking. arXiv:2507.06990

[4] Stirbu V, Meijer van de Griend A (2026) Observing the quantum compiler through automatic
experiment tracking for Qiskit. arXiv:2608.05041

[5] Peltonen J, Stirbu V, Mikkonen T, Pautasso C (2026) Toward standardized quantum provenance:
A cross-provider analysis, unified API, and reference prototype. arXiv:2608.08272

[6] Weder B, Barzen J, Beisel M, Bühler F, Georg D, Leymann F, Stiliadou L (2024) Qunicorn: A
middleware for the unified execution across heterogeneous quantum cloud offerings.
arXiv:2411.06889

[7] Finžgar JR, Ross P, Hölscher L, Klepsch J, Luckow A (2022) QUARK: A framework for quantum
computing application benchmarking. In: Proc. IEEE Int. Conf. Quantum Computing and Engineering
(QCE), pp 226–237. doi:10.1109/QCE53715.2022.00042

[8] Cosentino A, Li C, Russo V, Chase BA, Lubinski T, Niu S, Patel N, Shammah N, Zeng WJ (2026)
Metriq: A collaborative platform for benchmarking quantum computers. arXiv:2603.08680

[9] Gierisch V, Mauerer W (2025) QEF: Reproducible and exploratory quantum software experiments.
arXiv:2511.04563

[10] Teegarden D, Casey A, Serpa FG, Becker P, Brahme A, Kataria S, Lopata P (2026) Three months in
the life of cloud quantum computing. arXiv:2601.09943

[11] Zaharia M et al (2018) Accelerating the machine learning lifecycle with MLflow. IEEE Data Eng
Bull 41(4):39–45. http://sites.computer.org/debull/A18dec/p39.pdf

[12] Schlegel M, Sattler K-U (2023) MLflow2PROV: Extracting provenance from machine learning
experiments. In: Proc. 7th Workshop on Data Management for End-to-End Machine Learning
(DEEM@SIGMOD). doi:10.1145/3595360.3595859

[13] Souza R et al (2022) Workflow provenance in the lifecycle of scientific machine learning.
Concurrency and Computation: Practice and Experience 34(14). doi:10.1002/cpe.6544

[14] Rupprecht L, Davis JC, Arnold C, Gur Y, Bhagwat D (2020) Improving reproducibility of data
science pipelines through transparent provenance capture. Proc VLDB Endow 13(12).
doi:10.14778/3415478.3415556

[15] Alvaro P, Rosen J, Hellerstein JM (2015) Lineage-driven fault injection. In: Proc. ACM
SIGMOD. doi:10.1145/2723372.2723711

[16] Schelter S, Lange D, Schmidt P, Celikel M, Biessmann F, Grafberger A (2018) Automating
large-scale data quality verification. Proc VLDB Endow 11(12):1781–1794.
doi:10.14778/3229863.3229867

[17] Bantilan N (2020) pandera: Statistical data validation of pandas dataframes. In: Proc. 19th
Python in Science Conf. (SciPy), pp 116–124. doi:10.25080/Majora-342d178e-010

[18] Great Expectations (2026) `great-expectations/great_expectations`, software; the repository
now lives at `fivetran/great_expectations`, to which the original address redirects.
https://github.com/fivetran/great_expectations. Accessed 11 Nov 2026

[19] Kanewala U, Bieman JM (2014) Testing scientific software: A systematic literature review.
Inf Softw Technol 56(10):1219–1232. doi:10.1016/j.infsof.2014.05.006

[20] Chen H, Phani A, Schelter S (2026) PrismaDV: Automated task-aware data unit test generation.
arXiv:2604.21765

[21] Mölder F et al (2021) Sustainable data analysis with Snakemake. F1000Research 10:33.
doi:10.12688/f1000research.29032.2

[22] Soiland-Reyes S et al (2022) Packaging research artefacts with RO-Crate. Data Science
5(2):97–138. doi:10.3233/DS-210053

[23] Chirigati F, Rampin R, Shasha D, Freire J (2016) ReproZip: Computational reproducibility with
ease. In: Proc. ACM SIGMOD. doi:10.1145/2882903.2899401

[24] Greff K, Klein A, Chovanec M, Hutter F, Schmidhuber J (2017) The Sacred infrastructure for
computational research. In: Proc. 16th Python in Science Conf. (SciPy).
doi:10.25080/shinma-7f4c6e7-008

[25] Iterative (2026) `iterative/dvc` — Data Version Control, software. The repository at `iterative/dvc` now redirects to `treeverse/dvc`. https://dvc.org. Accessed 9 Nov 2026

[26] Köster D, Franz M, Zec B, Hoess N, Ramsauer R, Mauerer W (2026) Works on my QPU:
Reproducibility in quantum computing research. arXiv:2607.08348

[27] Mauerer W, Scherzinger S (2022) 1-2-3 reproducibility for quantum software experiments. In:
Proc. IEEE Int. Conf. Software Analysis, Evolution and Reengineering (SANER).
doi:10.1109/SANER53432.2022.00148

[28] Ye B, Liang P, Tavassoli Sabzevari M, Khan AA (2026) Auditing empirical comparisons in quantum
software. arXiv:2607.00516v1. Later versions carry the title "When A beats B needs evidence: CLAIMSTAB-QC for auditing comparative claims in quantum software" (v5, 11 Nov 2026); the figures
quoted here are v1's

[29] Köster D, Mauerer W (2026) Claim against measurement: Statistical artefacts in quantum error
mitigation benchmarks. arXiv:2605.29872

[30] Ohto H, Ishimoto Y, Matsumoto S, Kusumoto S (2026) On the reproducibility of quantum software
defect datasets: A case study of Bugs4Q. arXiv:2606.27124 (ICSME 2026, replication track)

[31] Amazon Web Services (2026) Cost tracking and saving: Setting spending limits for Amazon Braket
QPUs. Amazon Braket Developer Guide, accessed 11 Nov 2026 (the "Spending limits" page read on
27 Sep 2026 has since moved there), and `CreateSpendingLimit`, Amazon Braket API Reference, accessed
27 Sep 2026; announced on the AWS Quantum Technologies Blog, 21 Nov 2025. The refusal for a
simulator device quoted in Section 5.2 is this project's own observation of the API.
https://docs.aws.amazon.com/braket/latest/developerguide/braket-pricing.html
https://docs.aws.amazon.com/braket/latest/APIReference/API_CreateSpendingLimit.html

[32] Amazon Web Services (2026) Managing your costs with AWS Budgets. Documentation.
https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html. Accessed
27 Sep 2026

[33] Amazon Web Services (2026) `aws-samples/cost-control-for-amazon-braket`, commit `19eaad6`:
EventBridge task-state events, Lambda, DynamoDB, CloudWatch and an IAM deny on
`braket:CreateQuantumTask` (announced on the AWS Quantum Technologies Blog, 31 May 2023). The
deployment measured in Section 5.2 is of that commit. https://github.com/aws-samples/cost-control-for-amazon-braket/commit/19eaad6f5c34228b3d50887ee6ac903082f6e6ff. Accessed 27 Sep 2026

[34] Anders CJ, Nicoli KA, Wu B, Elosegui N, Pedrielli S, Funcke L, Jansen K, Kühn S, Nakajima S
(2025) Adaptive observation cost control for variational quantum eigensolvers. arXiv:2502.01704

[35] Szefer J (2025) Exploiting reset operations in cloud-based quantum computers to run quantum
circuits for free. arXiv:2512.14582

[36] Open Policy Agent (2026) Open Policy Agent, a CNCF project. https://www.openpolicyagent.org.
Accessed 9 Nov 2026

[37] Isfan M-C, Caramete L-I, Caramete A (2026) Evaluating state-of-the-art cloud quantum
computers for quantum neural networks in gravitational waves data analysis. arXiv:2601.14036

[38] Association for Computing Machinery (2026) Artifact review and badging — current, v1.1.
https://www.acm.org/publications/policies/artifact-review-and-badging-current. Accessed
27 Sep 2026

[39] Goodman SN, Fanelli D, Ioannidis JPA (2016) What does research reproducibility mean? Sci
Transl Med 8(341):341ps12. doi:10.1126/scitranslmed.aaf5027

[40] Plesser HE (2018) Reproducibility vs. replicability: A brief history of a confused
terminology. Front Neuroinform 11:76. doi:10.3389/fninf.2017.00076

[41] Bergholm V et al (2018) PennyLane: Automatic differentiation of hybrid quantum-classical
computations. arXiv:1811.04968

[42] Amazon Web Services (2026) Create a Hybrid Job: Using checkpoints. Amazon Braket Developer
Guide.
https://docs.aws.amazon.com/braket/latest/developerguide/braket-jobs-first.html#braket-jobs-checkpoints.
Accessed 9 Nov 2026

[43] Amazon Web Services (2026) Amazon Braket pricing: IonQ Forte $0.30 per task and $0.08 per
shot; the SV1 on-demand simulator at $0.075 per minute, with a minimum billing duration of 3 seconds. The same
prices were billed to this project in August 2026. https://aws.amazon.com/braket/pricing/. Accessed
9 Nov 2026

[44] Leo S et al (2024) Recording provenance of workflow runs with RO-Crate. PLOS ONE
19(9):e0309210. doi:10.1371/journal.pone.0309210

[45] Suetake H, Fukusato T, Igarashi T, Ohta T (2023) A workflow reproducibility scale for
automatic validation of biological interpretation results. GigaScience 12:giad031.
doi:10.1093/gigascience/giad031

## Supplement

[1] Amazon Web Services (2026) `aws-samples/cost-control-for-amazon-braket`, commit `19eaad6`:
EventBridge task-state events, Lambda, DynamoDB, CloudWatch and an IAM deny on
`braket:CreateQuantumTask` (announced on the AWS Quantum Technologies Blog, 31 May 2023). The
deployment measured in Section 5.2 of the main text is of that commit. Accessed 27 Sep 2026
