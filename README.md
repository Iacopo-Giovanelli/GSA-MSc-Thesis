<a id="readme-top"></a>

[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![project_license][license-shield]][license-url]
[![LinkedIn][linkedin-shield]][linkedin-url]

<br />
<div align="center">

  <h3 align="center">Global sensitivity analysis of the operational uncertainty of the Italian power system</h3>
  <p align="center">
    This repository contains the modelling, post-processing and uncertainty analysis workflow developed for a Master's thesis in Energy Engineering at Politecnico di Milano.
    <br />
    <br />
    <a href="https://github.com/iacopogiovanelli/GSA-MSc-Thesis/blob/main/.documents/executive-summary.pdf">Executive summary</a>
  </p>
  
  <div style="display: flex; justify-content: center; gap: 16px;">
    <img src=".images/distribution.png" alt="Distribution" style="width: 48%;">
    <img src=".images/rankings.png" alt="Rankings" style="width: 48%;">
  </div>
</div>

## About

The study evaluates the operational robustness of five alternative national
electricity capacity plans using a seven-region Calliope model representing
the Italian electricity market zones.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Technologies

* [![Calliope][Calliope-badge]][Calliope-url]
* [![Python][Python-badge]][Python-url]
* [![pandas][pandas-badge]][pandas-url]
* [![NumPy][NumPy-badge]][NumPy-url]
* [![Matplotlib][Matplotlib-badge]][Matplotlib-url]
* [![SALib][SALib-badge]][SALib-url]
* [![scikit-learn][sklearn-badge]][sklearn-url]
* [![Pyomo][Pyomo-badge]][Pyomo-url]

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Methodology

The analysis includes:

- operation of 5 alternative national capacity plans;
- selection of 10 morris trajectories out of 1000 generated;
- simulation of 350 uncertainty scenarios per plan;
- calculation and validation of operational indicators;
- global sensitivity analysis using the Morris method;
- vulnerability assessment under deep uncertainty;
- scenario discovery using the Patient Rule Induction Method;
- comparison of operational costs, carbon dioxide emissions and natural gas
  dependence.

A total of 1,750 model runs are analysed.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Repository structure

- `model/`: Calliope model configuration and input definitions;
- `scenarios/`: capacity plans and uncertainty definitions;
- `scripts/`: model execution, post-processing and analysis code;
- `data/aggregated/`: aggregated uncertain inputs and operational indicators;
- `data/nominal/`: selected nominal-plan results;
- `results/`: Morris, PRIM, DMDU and graphical outputs;
- `docs/`: methodology and reproducibility documentation;
- `tests/`: validation tests for the post-processing workflow.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Data organisation

Complete Calliope outputs and individual per-run files are not stored in this
repository because of their size.

The repository provides aggregated datasets containing:

- 350 runs for each capacity plan;
- 1,750 runs in total;
- Morris trajectory and step identifiers;
- realised uncertain inputs;
- recalculated operational indicators.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Citation

Citation metadata will be provided in `CITATION.cff`.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Licence

Software and data licences will be assigned after verification of the licensing conditions of all external datasets.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

[contributors-shield]: https://img.shields.io/github/contributors/github_username/repo_name.svg?style=for-the-badge
[contributors-url]: https://github.com/iacopogiovanelli/GSA-MSc-Thesis/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/github_username/repo_name.svg?style=for-the-badge
[forks-url]: https://github.com/iacopogiovanelli/GSA-MSc-Thesis/network/members
[stars-shield]: https://img.shields.io/github/stars/github_username/repo_name.svg?style=for-the-badge
[stars-url]: https://github.com/iacopogiovanelli/GSA-MSc-Thesis/stargazers
[issues-shield]: https://img.shields.io/github/issues/github_username/repo_name.svg?style=for-the-badge
[issues-url]: https://github.com/iacopogiovanelli/GSA-MSc-Thesis/issues
[license-shield]: https://img.shields.io/github/license/github_username/repo_name.svg?style=for-the-badge
[license-url]: https://github.com/iacopogiovanelli/GSA-MSc-Thesis/blob/master/LICENSE.txt
[linkedin-shield]: https://img.shields.io/badge/-LinkedIn-black.svg?style=for-the-badge&logo=linkedin&colorB=555
[linkedin-url]: https://linkedin.com/in/linkedin_username
[product-screenshot]: images/screenshot.png
[Python-badge]: https://img.shields.io/badge/Python-3.9-3776AB?style=for-the-badge&logo=python&logoColor=white
[Python-url]: https://www.python.org/
[Calliope-badge]: https://img.shields.io/badge/Calliope-0.6.10-2C5F8A?style=for-the-badge
[Calliope-url]: https://calliope.readthedocs.io/
[pandas-badge]: https://img.shields.io/badge/pandas-2.1-150458?style=for-the-badge&logo=pandas&logoColor=white
[pandas-url]: https://pandas.pydata.org/
[NumPy-badge]: https://img.shields.io/badge/NumPy-1.23-013243?style=for-the-badge&logo=numpy&logoColor=white
[NumPy-url]: https://numpy.org/
[Matplotlib-badge]: https://img.shields.io/badge/Matplotlib-3.9-11557C?style=for-the-badge&logo=matplotlib&logoColor=white
[Matplotlib-url]: https://matplotlib.org/
[seaborn-badge]: https://img.shields.io/badge/seaborn-0.13-76B7B2?style=for-the-badge
[seaborn-url]: https://seaborn.pydata.org/
[SALib-badge]: https://img.shields.io/badge/SALib-1.5-8A2BE2?style=for-the-badge
[SALib-url]: https://salib.readthedocs.io/
[sklearn-badge]: https://img.shields.io/badge/scikit--learn-1.2-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white
[sklearn-url]: https://scikit-learn.org/
[EMA-badge]: https://img.shields.io/badge/EMA--Workbench-PRIM%20%26%20DMDU-FF6F00?style=for-the-badge
[EMA-url]: https://ema-workbench.readthedocs.io/
[Pyomo-badge]: https://img.shields.io/badge/Pyomo-6.4-D22128?style=for-the-badge
[Pyomo-url]: https://www.pyomo.org/