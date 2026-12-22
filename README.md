# Profiling Failed GPU Jobs

[![Open in nbviewer](https://img.shields.io/badge/Open%20in-nbviewer-orange?logo=jupyter)](https://nbviewer.org/github/JeremyHunt-DSML/gpu-failure-mode-profiling/blob/main/gpu_failure_mode_profiling.ipynb)

### Sorting Cloud GPU Failures with Unsupervised Learning

**One of the clearest signs that a GPU job was in trouble was how little it used the GPU. 82.5% of failed records averaged under 1% GPU use, compared to 31.1% of successful ones.**

When a GPU job fails on a large cloud cluster, somebody has to figure out *why* - and right now that somebody is usually a tired on-call engineer sifting through telemetry logs at 2 a.m. This project is a prototype for that triage step. It takes the raw hardware telemetry from a failed job and sorts it into a named group, so infrastructure teams have a place to point their attention instead of starting every postmortem from scratch.

---

## 🧩 The Problem (and the Plot Twist)

The original plan was a textbook binary classifier: healthy jobs vs. failed jobs. Then we merged the sensor telemetry with the job-status table, and **100% of the surviving records were failures.** We figured Alibaba only kept telemetry for jobs that died, so we changed course: instead of predicting *whether* a job fails, profile the distinct *ways* GPU jobs fail.

The real plot twist showed up later, and with it a bit of egg on our faces. Our filter was looking for jobs marked `Completed`, but this dataset calls a successful job `Terminated`. We had tossed out 19,784 healthy records without noticing.

By then, *how* a job failed had turned out to be the more useful question anyway, so we stuck with it. Now the healthy jobs are back, and they're a handy measuring stick, since a pattern in the failures only means something if healthy jobs don't look exactly the same.

## 🛠️ Skills & Technologies

- **Language:** Python
- **Libraries:** pandas, scikit-learn, matplotlib, seaborn
- **Unsupervised Learning:** K-Means (primary), DBSCAN and Isolation Forest (comparison/validation)
- **Feature Engineering:** derived a low-GPU-use flag, a memory-pressure ratio, a CPU/GPU imbalance metric, and a composite GPU stress score from raw telemetry
- **Workflow:** leakage-safe scaling via `Pipeline`, PCA for visualization, dimensionality reduction, and a rules-based labeler that turns clusters into human-readable names

## 📊 What We Found

**Low GPU use is a warning sign.** When a record averaged under 1% GPU use, there was about a 48% chance it came from a failed job. At 1% or more, that dropped to 8%. Plenty of healthy jobs barely use the GPU too, so it isn't a death sentence, but it's a heck of a hint. It holds up if you count jobs instead of records, too (82.7% vs. 31.3%). Out of all 10 sensors, only GPU memory use was a better clue, and it won by a hair.

K-Means then sorted the 6,765 failed records (from 5,888 jobs) into four groups:

| Cluster | Share | Name | What It Looks Like |
|--------:|:-----:|:-----|:-------------------|
| 0 | **79.1%** | Barely Touched the GPU | Every record averaged under 1% GPU use, and most never registered any |
| 1 | 17.7% | Used the GPU, Then Failed | Averaged about 19% GPU use before going down, though 6% of them were still under 1% |
| 2 | 2.9% | Heavy Network Traffic | Moved more than 20 times the data of the big group, but 78% of them barely used the GPU |
| 3 | 0.2% | Extreme Outlier | 13 records with CPU, GPU, and memory use off the charts - flagged for human review |

**Why four groups?** The silhouette score actually liked K=2 better (0.93 vs. 0.61), but only because it walls off 18 extreme outliers and lumps everything else into one giant bucket. K=4 is the first one that separates the jobs that barely touched the GPU from the ones that used it, and that's the split an on-call engineer would care about.

**How much of that is us?** We built the low-GPU-use flag ourselves, so we took it away to see what would happen. The outliers and the network group held together, but the two biggest groups melted into one. So the 1% line is a useful one that we drew, not something the model discovered by itself.

**One and a half more opinions:** Isolation Forest flagged all 13 of the extreme outliers and 62% of the network group, but only 2 of the 5,354 records in the big group. DBSCAN looked like it agreed with our 1% line too, until we realized that our own flag had forced it to. Without the flag, its biggest group mixed 5,339 low-GPU records with 907 that used the GPU.

## 💡 The Business Takeaway

**If a job is sitting on an expensive GPU and barely touching it, go find out why.** That one check would catch most of the failures in this dataset, along with a fair number of healthy jobs.

We'd start with the launch logs. A bad launch is a good theory, but the telemetry can't prove it. The sensor readings are averages over a job's whole life, so they don't tell us when anything went wrong. Of the low-GPU failed records with an end time, only 16% were over within a minute of being submitted, and 13% took more than an hour.

## 🚦 Is It Production-Ready?

Honest answer: not as a standalone system, but yes as a diagnostic decision-support tool. Wired into a cluster-management dashboard, it can sort each new failure and give the on-call engineer a place to start.

What it **can't** do is predict failures before they occur. The healthy jobs are in this dataset, so training a classifier is possible, but a true early warning system would need sensor readings from a job's first few minutes instead of averages over its whole life. The group names are also just a starting point, and someone who runs GPU clusters for a living should check them against the logs.

## 📁 What's in Here

- `gpu_failure_mode_profiling.ipynb` - the full notebook: EDA, data prep, feature engineering, modeling, and evaluation, with commentary throughout
- `cleaned_gpu_failures.csv` - the model-ready dataset the data-prep stage saves (6,765 rows, 14 features), so the modeling sections can run on their own
- `project_writeup.pdf` - the formal project writeup
- `requirements.txt` - Python packages

## ▶️ Run It

```bash
pip install -r requirements.txt
jupyter notebook gpu_failure_mode_profiling.ipynb   # Run All
```

The first section downloads the dataset from Kaggle with `kagglehub` (about 3.8 GB), which may ask you to sign in with a free Kaggle account. In a hurry? Start at **Model Building & Evaluation** (Section 9): it loads `cleaned_gpu_failures.csv` from this repo and reproduces every clustering result without the download. (The comparison with successful jobs needs the full dataset.)

## 📦 Data

[Alibaba GPU Cluster Trace (`cluster-trace-gpu-v2020`)](https://www.kaggle.com/datasets/derrickmwiti/cluster-trace-gpu-v2020) via Kaggle - real-world telemetry from thousands of GPU nodes, widely used as a benchmark for cloud AI infrastructure research. The full dataset is about 3.8 GB (the sensor table alone is about 1 GB), so the notebook pulls a reproducible 1% random sample (fixed seed) and merges it with the job-status table. Column definitions are in [Alibaba's documentation](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-gpu-v2020/README.md).

---

*Built end-to-end in Python.*
