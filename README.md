
# scTIDE

## Overview

A critical state or tipping point often represents the threshold where a biological system transitions from one stable state to another. Deciphering critical transitions and their associated signaling molecules is essential for elucidating complex biological processes and for enabling timely interventions to avert or postpone catastrophic deteriorations. 

This study introduces a novel framework, **Single-cell Tipping-point Identification via Distributional Embedding (scTIDE)**, which integrates a manifold-based graph with optimal-transport conditional flow matching (OT-CFM) to capture intrinsic topological features and identify critical transitions at the individual-cell level (Figure 1A). Specifically, scTIDE effectively quantifies dynamic differences between the reference distribution (derived from reference manifold-based graph) and the perturbed distribution (inferred from perturbed manifold-based graph) for a given case cell using OT-CFM, thereby identifying critical stages and key signaling molecules. 

The proposed scTIDE mainly supports the following PES-based downstream analyses, including (Figure 1B): 
* **(i)** characterization of complex biological progression and identification of critical transitions at the individual-cell level; 
* **(ii)** prediction of the likelihood of critical states in unseen cells using a deep learning classifier trained on PES of signaling genes; 
* **(iii)** transformation of sparse single-cell gene expression profiles into non-sparse PES representations, enabling PES-based dimensionality reduction and clustering.
<p align="center">
  <img src="./assets/overview.png" alt="scTIDE Framework" width="850">
</p>



## Usage

**step 1. Create your environment and install required packages**

```bash
conda env create -f environment.yaml
conda activate scTIDE

```

**step 2. Save the preprocessed RNA-seq datasets into `./data`**



#### Examples

The radial progenitor proliferation dataset captures transcriptional dynamics of RPs from E11.5 to E17.5, highlighting the maintenance and reinforcement of their identity during the transition from a proliferative to a non-proliferative state. In total, single cells were profiled across four time points: E11.5 (1418 cells), E13.5 (1137 cells), E15.5 (2955 cells), and E17.5 (880 cells). Gene expression profiling data can be accessed at: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE107122. The RP development data is saved in `./data/`.

Make sure your data file tree is similar to the following:

```text
scTIDE
├── main.py
├── data/
│   ├── GSE107122.csv (the entire dataset with all periods)
│   ├── ......
├── split_output/ (an automatically generated folder saving the temporary splited periods data from the entire dataset)
│   ├── 135.csv
│   ├── 155.csv
│   ├── 175.csv
│   ├── ......

```

**step 3. Calculate PES by scTIDE to identify the critical transition stage**

```bash
python main.py

```

* The PES result is visualized by a boxplot at `boxplot.png`.
* The PES matrix for each period is saved as `135(stage name)__revise.csv` at `./all_results`.

## Citation
Jiayuan Zhong, Bowen Niu, et al. scTIDE: deciphering critical transitions through cell-perturbed manifold-based graph and optimal transport conditional flow matching
