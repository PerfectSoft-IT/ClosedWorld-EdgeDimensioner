# ClosedWorld-EdgeDimensioner: Engset-Based Resource Optimization

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)


## Overview

Contemporary Edge AI systems in Industry 4.0 often suffer from severe hardware over-provisioning. This framework introduces a closed-world dimensioning paradigm for Multi-Tier Edge architectures using finite-source teletraffic theory. By treating heavy video analytics as overflow traffic, the system is modeled via a multi-rate Engset distribution and a modified Fredericks-Hayward approach to capture exact variance distortion.

**ClosedWorld-EdgeDimensioner** is a rigorous, open-source mathematical framework designed for the exact capacity provisioning and Capital Expenditure (CAPEX) optimization of localized Edge AI compute clusters. 

This framework establishes a new paradigm by treating the physical industrial environment as a strict **closed-world overflow system** using finite-source teletraffic theory. 

By utilizing synthetic spatial bounding box logs (Ground Truth) from **NVIDIA Omniverse**, the framework treats heavy video analytics as overflow traffic. It processes these spatial logs using a **Time-Fractioning Algorithm** to translate multi-agent frame-sharing into statistically independent variables, feeding them into a multi-rate Engset distribution to solve the inverse dimensioning problem under strict Service Level Agreements ($P_{\text{loss}} \le 1.0\%$).


## Architectural Scope & Overflow Analytics

This repository implements the mathematical core for dimensioning multi-tier overflow architectures. It bridges the gap between the open-source **SoftwareX** contribution and enterprise-level overflow modeling.

1. **The $V^s \to 0$ Overflow Architecture (SoftwareX Contribution):** In many industrial setups, primary edge nodes (Tier-1) execute lightweight, zero-cost Video Motion Detection (VMD). Consequently, their capacity for heavy DNN analytics is asymptotically zero ($V^s \to 0$). Under this constraint, 100% of the spatial traffic overflows to the central cluster (Tier-2) without variance distortion ($Z=1$ relative to the offered traffic). This allows the exact multi-rate **Kaufman-Roberts recursion** provided in this repository to autonomously and perfectly dimension the central resources.
2. **Beyond $V^s \to 0$ (PerfectSoft NDE Integration):** Deploying physical AI accelerators at Tier-1 ($V^s > 0$) causes the residual overflow traffic to exhibit severely truncated variance (peakedness factor $Z_0 < 1$). To resolve these complex Multi-Tier topologies, this repository acts as a rigorous **Traffic Vector Generator**. It extracts the exact finite-source parameters ($N, \gamma, \mu, d_c$) required by the enterprise-level [**PerfectSoft Network Dimensioning Engine (NDE)**](https://perfectsoft.it/rnd/network-dimensioning-engine/), which implements the full BPP-BPM overflow variance framework.


## Key Features

* **2D BEV Digital Twin Visualizer**: An interactive OpenCV rendering engine for spatial data extraction and Camera-Centric teletraffic zone definition.
* **Automated Spatial Data Ingestion**: Securely retrieves spatial datasets (calibration matrices, maps, Ground Truth logs) directly from the HuggingFace API.
* **Time-Fractioning Algorithm**: Mathematically resolves multi-agent frame-sharing by converting physical image overlap into statistically disjoint time allocations. This ensures model validity for the recursive Engset state equations.
* **Temporal Ensembling Verification**: Demonstrates that intentional teletraffic frame loss ($P_{\text{loss}} \le 1.0\%$) is safely mitigated by Temporal Ensembling, preserving effective system recall without degrading safety-critical Service Level Agreements (SLAs).
* **Discrete-Time Markovian Extractor**: Iterates video frames as atomic time quanta to extract precise, dimensionless Arrival ($\gamma$) and Service ($\mu$) intensities, backed by an algebraic integrity verification.
* **Multi-Rate Kaufman-Roberts Solver**: Executes a deterministic bisection search across the multi-rate state space to compute the precise server allocation (Allocation Units) constrained by the Call Congestion SLA target.

---

## 2D Warehouse Digital Twin & Visualizer

To isolate the mathematical dimensioning engine from underlying computer vision inaccuracies, the framework ingests synthetic Ground Truth bounding box logs. The provided interactive Bird's-Eye View (BEV) rendering engine flattens 3D spatial behavior, providing a noise-free environment for extracting Camera-Centric teletraffic zones.

![Digital Twin Visualizer](src/img_visualizer_mockup.png)  
*(Example of the interactive 2D Digital Twin processing Ground Truth logs and extracting spatial boundaries).*

---

## Analytical Visualizations

Executing the 5th notebook generates rigorous analytical plots benchmarking the framework:


### 1. CAPEX Capacity Verification Graph

Validated against the synthetic NVIDIA PhysicalAI-SmartSpaces dataset, this plot proves the multi-rate Engset distribution is the mathematically appropriate model. It achieves a direct hardware resource reduction compared to heuristic computer vision peak provisioning, effectively eliminating the over-provisioning tendencies of heuristic computer vision models.

![CAPEX Benchmarking](src/img_capex_model_verification.png)



### 2. QoS/QoE Robustness Verification

Using cumulative binomial distribution modeling, this plot demonstrates that a controlled teletraffic frame loss target of $P_{\text{loss}} \le 1.0\%$ is safely absorbed by Temporal Ensembling. It demonstrates that intentional frame dropping introduces strictly zero degradation to effective system recall.

![Robustness Proof](src/img_cv_robustness_proof.png)



---

## Repository Structure & Execution Pipeline

```text
.
├── config.yaml                          # Centralized configuration (paths, SLA targets, UI limits)
├── requirements.txt                     # Direct Python dependencies
├── data/                                # Raw Omniverse logs and processed CSV matrices
├── logs/                                # Historical repository journal and output logs
├── output/plots/                        # Publication-ready analytical graphs
├── src/
│   ├── logger.py                        # Global logging framework configuration
│   ├── step01_data_fetcher.py           # HuggingFace automated dataset ingestion engine
│   ├── step01_visualizer.py             # Interactive OpenCV 2D BEV rendering interface
│   ├── step02_markov_extractor.py       # Discrete state machine and intensity calculator
│   ├── step03_traffic_formulator.py     # CSV traffic class mapping matrix generator
│   ├── step04_math_engine.py            # Kaufman-Roberts multi-rate bisection recursion solver
│   └── step05_empirical_verification.py # Plot generator and experiment journaling repository
├── 01_spatial_data_visualizer.ipynb     # (Step 1) Ingestion & BEV UI
├── 02_markovian_state_extractor.ipynb   # (Step 2) Extractor & Diagnostic Proof
├── 03_traffic_class_formulator.ipynb    # (Step 3) CSV Formulator
├── 04_single_tier_math_engine.ipynb     # (Step 4) K-R Recursion Solver
└── 05_empirical_verification.ipynb      # (Step 5) Visualizations & Benchmarking

```

**IMPORTANT:** To reproduce the methodology, install the dependencies (`pip install -r requirements.txt`) and execute the Jupyter Notebooks sequentially from `01` to `05` from the main folder.



## Installation

Ensure you have Python 3.12+ installed. Install the required dependencies:
```
pip install -r requirements.txt

```


## Usage

1.  Configure your hardware parameters, paths, and SLA targets in `config.yaml`.
    
2.  Run the pipeline sequentially using Jupyter Notebook or Jupyter Lab:
    
    
    ```
    jupyter notebook
    
    ```
    
    _Then, open and execute the following notebooks in order:_

    ```
    -   `01_spatial_data_visualizer.ipynb`
    -   `02_markovian_state_extractor.ipynb`
    -   `03_traffic_class_formulator.ipynb`
    -   `04_single_tier_math_engine.ipynb`
    -   `05_empirical_verification.ipynb`
    ```

3.  Analytical plots and master logs will be exported to the `output/plots` and `logs` directories, respectively.
    
 **Note:** If the automated HuggingFace dataset download in Step 1 fails due to gated access, please manually download the track files from the NVIDIA AI City Challenge [2025](https://www.aicitychallenge.org/2025-track1/) and [2026](https://www.aicitychallenge.org/2026-track1/) and place them in the `data/raw/` directory.



## License

This project is licensed under the GNU General Public License v3.0 (GPL-3.0) - see the [LICENSE](https://www.google.com/search?q=LICENSE) file for details.


## Citation & Acknowledgment

This project utilizes the **NVIDIA PhysicalAI-SmartSpaces** dataset from the AI City Challenge (Track 1). The dataset is publicly available on HuggingFace and is used under the **Creative Commons Attribution 4.0 International (CC-BY 4.0)** license. We do not claim ownership of these spatial logs.

If you use this software in your research or academic publications, please cite the repository directly using its Zenodo DOI (an accompanying article is currently in preparation for *SoftwareX*):

> Kmiecik, D. (2026). *ClosedWorld-EdgeDimensioner: Engset-Based Resource Optimization* [Software]. Zenodo. https://doi.org/10.5281/zenodo.21196902

<!--
For the related theoretical framework and multi-tier variance analysis, please refer to our accepted ICIP paper (DOI will be updated upon proceedings publication):

> Kmiecik, D., & Dziembowski, A. (2026). *Closed-World Edge Dimensioning: Engset-Based Resource Optimization for Spatial Micro-Zones in Industry 4.0*. **IEEE International Conference on Image Processing (ICIP)**. (Accepted for publication).
-->

Advanced multi-tier system dimensioning ($V^s > 0$) extending this repository's output vectors was conducted using the [**PerfectSoft Network Dimensioning Engine (NDE)**](https://perfectsoft.it/rnd/network-dimensioning-engine/).
