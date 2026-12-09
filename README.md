α,β-CROWN (alpha-beta-CROWN): A Fast and Scalable Neural Network Verifier with Efficient Bound Propagation
======================

<p align="center">
<a href="https://abcrown.org/"><img src="https://www.huan-zhang.com/images/upload/alpha-beta-crown/logo_2022.png" width="36%"></a>
</p>

α,β-CROWN (alpha-beta-CROWN) is a neural network verifier based on an efficient
linear bound propagation framework and branch and bound. It can be accelerated
efficiently on **GPUs** and can scale to relatively large convolutional
networks (e.g., millions of parameters). It also supports a wide range of
neural network architectures (e.g., **CNN**, **ResNet**, and various activation
functions), thanks to the versatile
**[auto\_LiRPA](http://github.com/Verified-Intelligence/auto_LiRPA) library developed by us**.
α,β-CROWN can provide provable robustness guarantees against adversarial
attacks and can also verify other general properties of neural networks,
such as [Lyapunov stability](https://arxiv.org/pdf/2404.07956) in control.

α,β-CROWN is the **winning verifier** in [VNN-COMP
2021](https://sites.google.com/view/vnn2021), [VNN-COMP
2022](https://sites.google.com/view/vnn2022), [VNN-COMP
2023](https://sites.google.com/view/vnn2023), [VNN-COMP 2024](https://sites.google.com/view/vnn2024), [VNN-COMP 2025](https://sites.google.com/view/vnn2025), and [VNN-COMP 2026](https://github.com/VNN-COMP/vnncomp2026_results) (International Verification of
Neural Networks Competition) with the highest total score, outperforming many
other neural network verifiers on a wide range of benchmarks over 6 years.
Details of competition results can be found in [VNN-COMP 2021
slides](https://docs.google.com/presentation/d/1oM3NqqU03EUqgQVc3bGK2ENgHa57u-W6Q63Vflkv000/edit#slide=id.ge4496ad360_14_21),
[report](https://arxiv.org/abs/2109.00498),
[VNN-COMP 2022 report](https://arxiv.org/pdf/2212.10376.pdf),
[VNN-COMP 2023 slides](https://github.com/ChristopherBrix/vnncomp2023_results/blob/main/SCORING/slides.pdf) and [report](https://arxiv.org/abs/2312.16760),
[VNN-COMP 2024 slides](https://docs.google.com/presentation/d/1RvZWeAdTfRC3bNtCqt84O6IIPoJBnF4jnsEvhTTxsPE/edit) and [report](https://www.arxiv.org/pdf/2412.19985), [VNN-COMP 2025 slides](https://docs.google.com/presentation/d/1ep-hGGotgWQF6SA0JIpQ6nFqs2lXoyuLMM-bORzNvrQ/edit?slide=id.p#slide=id.p),
and [VNN-COMP 2026 results](https://github.com/VNN-COMP/vnncomp2026_results).

The α,β-CROWN team is created and led by Prof. [Huan Zhang](https://huan-zhang.com/) at UIUC with contributions from multiple institutions. See the **list of contributors** [below](#developers-and-copyright).
α,β-CROWN combines our efforts in neural network verification in a series of
papers building up the bound propagation framework since 2018. See [Publications](#publications) below.

News (2025 - 2026)
----------------------
- α,β-CROWN now includes [**GEAR**](https://verified-intelligence.github.io/GEAR/)
  (NeurIPS 2026), a GPU-accelerated global solver that uses linear bound propagation
  for bounded continuous nonlinear programs. See the
  [GEAR repository](https://github.com/Verified-Intelligence/GEAR) for code,
  benchmarks, and experiment logs. (12/2026)
- α,β-CROWN now includes **SDP-CROWN**, a scalable bound propagation framework
  that uses semidefinite programming (SDP) to tighten the linear
  relaxations at a nonlinearity. See the
  [SDP-CROWN paper](https://arxiv.org/pdf/2506.06665) and the
  [affine-image extension](https://arxiv.org/pdf/2611.26978). (12/2026)
- α,β-CROWN is the winner of [VNN-COMP 2026](https://github.com/VNN-COMP/vnncomp2026_results). (08/2026)
- α,β-CROWN now provides a **new Python API** that allows users to run the verifier programmatically in Python **without** manually exporting ONNX models, writing VNNLIB specifications, or preparing config files. A good set of **default configuration automatically handles diverse verification scenarios**, while all options remain fully customizable through the API. (**See [API documentation](complete_verifier/docs/abcrown_api.md)**).
- α,β-CROWN is the winner of [VNN-COMP 2025](https://sites.google.com/view/vnn2025) and is **ranked top-1** in all [scored benchmarks](https://github.com/VNN-COMP/vnncomp2025_results/blob/main/SCORING-SMALL-TOL/latex/main.pdf). (08/2025)
- Bounding of computation graphs containing Jacobian operators now supports more nonlinear operators (e.g., ```tanh```, ```sigmoid```), enabling verification of [continuous-time Lyapunov stability](https://github.com/Verified-Intelligence/Two-Stage_Neural_Controller_Training). (12/2025)
- Clip-and-Verify ([Zhou et al., NeurIPS 2025](https://openreview.net/pdf?id=HuSSR12Yot)) efficiently handles linear constraints and can significantly reduce the number of subproblems handled during BaB. It consistently tightens bounds across multiple benchmarks. (12/2025)

Supported Features
----------------------

<p align="center">
<a href="https://arxiv.org/pdf/2103.06624.pdf"><img src="https://www.huan-zhang.com/images/upload/alpha-beta-crown/banner.png" width="100%"></a>
</p>

Our verifier consists of the following core algorithms:

* **CROWN** ([Zhang et al., 2018](https://arxiv.org/pdf/1811.00866.pdf)): the basic linear bound propagation framework for neural networks.
* **auto_LiRPA** ([Xu et al. 2020](https://arxiv.org/pdf/2002.12920.pdf)): linear bound propagation for general computational graphs.
* **α-CROWN** ([Xu et al., 2021](https://arxiv.org/pdf/2011.13824.pdf)): incomplete verification with gradient optimized bound propagation.
* **β-CROWN** ([Wang et al., 2021](https://arxiv.org/pdf/2103.06624.pdf)): complete verification with bound propagation and branch and bound for ReLU networks.
* **GenBaB** ([Shi et al., 2024](https://arxiv.org/pdf/2405.21063.pdf)): Branch and bound for general nonlinear functions.
* **GCP-CROWN** ([Zhang et al., 2022](https://arxiv.org/pdf/2208.05740.pdf)): CROWN-like bound propagation with general cutting plane constraints.
* **BaB-Attack** ([Zhang et al., 2022](https://proceedings.mlr.press/v162/zhang22ae/zhang22ae.pdf)): Branch and bound based adversarial attack for tackling hard instances.
* **MIP** ([Tjeng et al., 2017](https://arxiv.org/pdf/1711.07356.pdf)): mixed integer programming (slow but can be useful on small models).
* **INVPROP** ([Kotha et al., 2023](https://arxiv.org/pdf/2302.01404.pdf)): tightens bounds with constraints on model outputs, and computes provable preimages for neural networks.
* **BICCOS** ([Zhou et al., 2024](https://openreview.net/pdf?id=FwhM1Zpyft)): an effective cutting plane generation method outperforming the MIP-based cuts in GCP-CROWN.

The bound propagation engine in α,β-CROWN is implemented as a separate library, **[auto_LiRPA](https://github.com/Verified-Intelligence/auto_LiRPA) ([Xu et al. 2020](https://arxiv.org/pdf/2002.12920.pdf))**, for computing symbolic bounds for general computational graphs. We support these neural network architectures:

* Layers: fully connected (FC), convolutional (CNN), pooling (average pool and max pool), transposed convolution
* Activation functions or nonlinear functions: ReLU, sigmoid, tanh, arctan, sin, cos, tan, gelu, pow, multiplication and self-attention
* Residual connections, Transformers, LSTMs, and other irregular graphs

We support the following verification specifications:

* Lp norm perturbation (p=1,2,infinity, as often used in robustness verification)
* VNNLIB format input (at most two layers of AND/OR clause, as used in VNN-COMP)
* Any linear specifications on neural network output (which can be added as a linear layer)

We provide many example configurations in
[`complete_verifier/exp_configs`](/complete_verifier/exp_configs) directory to
start with:
* MNIST: MLP and CNN models (small models to help you get started)
* CIFAR-10, CIFAR-100, TinyImageNet: CNN and ResNet models with high dimensional inputs
* ACASXu, NN4sys, ML4ACOPF and other low input dimension models

And more examples in other repositories:
* Stability verification of NN controllers for discrete-time systems: [Verified-Intelligence/Lyapunov_Stable_NN_Controllers](https://github.com/Verified-Intelligence/Lyapunov_Stable_NN_Controllers) and continuous-time systems: [Verified-Intelligence/Two-Stage_Neural_Controller_Training](https://github.com/Verified-Intelligence/Two-Stage_Neural_Controller_Training).
* Branch-and-bound for models with non-ReLU nonlinearities and high dimensional inputs: [GenBaB](https://huggingface.co/datasets/zhouxingshi/GenBaB)

See the [Guide on Algorithm
Selection](/complete_verifier/docs/abcrown_usage.md#guide-on-algorithm-selection)
to find the most suitable example to get started.

Installation and Setup
----------------------

α,β-CROWN is tested on Python 3.11 and PyTorch 2.11 (recent versions may also work).
We use [`uv`](https://docs.astral.sh/uv/) for installation. Choose the PyTorch
build that matches your GPU driver; a CPU-only installation is also available.

Install `uv`:
```bash
# Install uv.
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone our verifier including the [auto_LiRPA](https://github.com/Verified-Intelligence/auto_LiRPA) submodule:
```bash
git clone --recursive https://github.com/Verified-Intelligence/alpha-beta-CROWN.git
cd alpha-beta-CROWN
```

Then create the environment and install all dependencies.

```bash
uv sync
# Activate the environment.
source .venv/bin/activate
```

Available extras are `cpu`, `cu126`, `cu128`, and `cu130`. Select one per
environment. For NVIDIA Volta GPUs such as the V100, use the CUDA 12.6 build:

```bash
uv pip install --reinstall torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu126
```

Alternatively, you could also install via pip (if you want to add α,β-CROWN to your existing environment):
```bash
cd alpha-beta-CROWN
pip install .
```


Unless you use MIP-based verification algorithms, a Gurobi license is *not needed* (in most use cases).
If you want to use MIP-based verification algorithms (which are feasible only for small models), you need to
install a Gurobi license with the `grbgetkey` command.  If you don't have
access to a license, by default, the above installation procedure includes a
free and restricted license, which is actually sufficient for many relatively
small NNs. If you use the GCP-CROWN verifier, an installation of IBM CPlex
solver is required. Instructions to install the CPlex solver can be found
in the [VNN-COMP benchmark instructions](/complete_verifier/docs/vnn_comp.md#installation).

If you want to run α,β-CROWN verifier on the VNN-COMP benchmarks
(e.g., to make a comparison to a new verifier), you can follow [this
guide](/complete_verifier/docs/vnn_comp.md).

Instructions
----------------------

Use the Python API to verify a PyTorch model by describing the input region and
desired output property with Python expressions, then calling `verify()`.
The API supplies default verifier settings and lets you customize them in Python.

The following example checks whether a two-class model keeps its predicted class
throughout an L-infinity input box:

```python
import torch
from abcrown import (
    ABCrownSolver, ConfigBuilder, IOConstraints, input_vars, output_vars,
)

# Small example model; replace it with your trained PyTorch model.
model = torch.nn.Sequential(
    torch.nn.Linear(2, 16), torch.nn.ReLU(), torch.nn.Linear(16, 2),
).eval()
sample = torch.tensor([0.5, -0.5])
eps = 0.01
with torch.no_grad():
    label = model(sample.unsqueeze(0)).argmax(dim=1).item()

x = input_vars(2)
y = output_vars(2)
constraints = IOConstraints(
    input_vars=x,
    output_vars=y,
    input_constraint=(x >= sample - eps) & (x <= sample + eps),
    output_constraint=y[label] > y[1 - label],
)

# Use CPU for this small example; choose "cuda" for GPU verification.
config = ConfigBuilder.from_defaults().set("general/device", "cpu")
solver = ABCrownSolver(model, x, y, config=config)
result = solver.verify(constraints=constraints)
print(result.status)
```

A `verified` result certifies the property throughout the input
region. A `falsified` result reports a counterexample;
`unknown` means the verifier has not resolved the property within its limits.

The API also provides `compute_bounds()`, `minimize()`, and `maximize()`.
See the [Python API documentation](complete_verifier/docs/abcrown_api.md) and
[Python examples](complete_verifier/examples_abcrown) for more applications
and configuration options.

### Global Nonlinear Optimization with GEAR

GEAR uses bounds from alpha-beta-CROWN to minimize or maximize a scalar
objective over a box with optional constraints. Run this small PyTorch example
from the repository root:

```bash
python -m complete_verifier.gear.example
```

The [example](complete_verifier/gear/example.py) uses CPU. GEAR reports a
candidate accepted at the configured feasibility tolerance and a separate
dual bound. The default feasibility tolerance is `1e-6`. Set the device to
`cuda` for GPU solving.

### Command-Line Benchmark Runs

For existing YAML configurations and VNNLIB benchmark properties, use the
`abcrown.py` command-line front-end. For example, the supplied CIFAR-10 ResNet
configuration runs with:

```bash
source .venv/bin/activate  # activate the uv environment
cd complete_verifier
python abcrown.py --config exp_configs/tutorial_examples/cifar_resnet_2b.yaml
```

You can find explanations for the most useful parameters in [this example config
file](/complete_verifier/exp_configs/tutorial_examples/cifar_resnet_2b.yaml). For detailed usage
and tutorial examples, please see the [Usage
Documentation](/complete_verifier/docs/abcrown_usage.md).  We also provide a
large range of examples in the
[`complete_verifier/exp_configs`](/complete_verifier/exp_configs) folder.


Publications
----------------------

If you use our verifier in your work, **please kindly cite our papers**:
- **CROWN** ([Zhang
et al., 2018](https://arxiv.org/pdf/1811.00866.pdf)),
**auto_LiRPA** ([Xu et al., 2020](https://arxiv.org/pdf/2002.12920.pdf)),
**α-CROWN** ([Xu et al., 2021](https://arxiv.org/pdf/2011.13824.pdf)),
**β-CROWN** ([Wang et al., 2021](https://arxiv.org/pdf/2103.06624.pdf)),
**GenBaB** ([Shi et al. 2024](https://arxiv.org/pdf/2405.21063.pdf)),
**GCP-CROWN** ([Zhang et al., 2022](https://arxiv.org/pdf/2208.05740.pdf)), and
**BICCOS** ([Zhou et al., NeurIPS 2024](https://openreview.net/pdf?id=FwhM1Zpyft)).
- **[Kotha et al., 2023](https://arxiv.org/pdf/2302.01404.pdf)** if you use constraints on the outputs of neural networks.
- **[Salman et al., 2019](https://arxiv.org/pdf/1902.08722)**,
if your work involves the convex relaxation of the NN verification.
- **[Zhang et al.
2022](https://proceedings.mlr.press/v162/zhang22ae/zhang22ae.pdf)**,
if you use our branch-and-bound based adversarial attack (falsifier).
We provide bibtex entries at the end of this section.

α,β-CROWN represents our continued efforts on neural network verification:

* **CROWN** ([Zhang et al. NeurIPS 2018](https://arxiv.org/pdf/1811.00866.pdf)) is a very efficient bound propagation based verification algorithm. CROWN propagates a linear inequality backward through the network and utilizes linear bounds to relax activation functions.

* The **"convex relaxation barrier"** ([Salman et al., NeurIPS 2019](https://arxiv.org/pdf/1902.08722)) paper concludes that optimizing the ReLU relaxation allows CROWN (referred to as a "greedy" primal space solver) to achieve the same solution as linear programming (LP) based verifiers.

* **auto_LiRPA** ([Xu et al., NeurIPS 2020](https://arxiv.org/pdf/2002.12920.pdf)) is a generalization of CROWN on general computational graphs and we also provide an efficient GPU implementation, the [auto\_LiRPA](https://github.com/Verified-Intelligence/auto_LiRPA) library.

* **α-CROWN** (sometimes referred to as optimized CROWN or optimized LiRPA) is used in the Fast-and-Complete verifier ([Xu et al., ICLR 2021](https://arxiv.org/pdf/2011.13824.pdf)), which jointly optimizes intermediate layer bounds and final layer bounds in CROWN via variable α. α-CROWN typically has greater power than LP since LP cannot cheaply tighten intermediate layer bounds.

* **β-CROWN** ([Wang et al., NeurIPS 2021](https://arxiv.org/pdf/2103.06624.pdf)) incorporates ReLU split constraints in branch and bound (BaB) into the CROWN bound propagation procedure via an additional optimizable parameter β. The combination of efficient and GPU-accelerated bound propagation with branch and bound produces a powerful and scalable neural network verifier.

* **BaB-Attack** ([Zhang et al., ICML 2022](https://proceedings.mlr.press/v162/zhang22ae/zhang22ae.pdf)) is a strong falsifier (adversarial attack) based on branch and bound, which can find adversarial examples for hard instances where gradient or input-space-search based methods cannot succeed.

* **GCP-CROWN** ([Zhang et al., NeurIPS 2022](https://arxiv.org/pdf/2208.05740.pdf)) enables the use of general cutting planes methods for neural network verification in a GPU-accelerated and very efficient bound propagation framework. Cutting planes can significantly strengthen bound tightness.

* **INVPROP** ([Kotha et al., NeurIPS 2023](https://arxiv.org/pdf/2302.01404.pdf)) handles constraints on the outputs of neural networks which enables tight and provable bounds on the preimage of a neural network. We demonstrated several applications, including OOD detection, backward reachability analysis for NN-controlled systems, and tightening bounds for robustness verification.

* **BICCOS** ([Zhou et al., NeurIPS 2024](https://openreview.net/pdf?id=FwhM1Zpyft)) generates effective cutting planes during branch-and-bound to tighten verification bounds. The cutting plane generation process is efficient and scalable and does not require a MIP solver. See the [BICCOS guide](complete_verifier/docs/biccos.md) for configuration, supported queries, and cut validity requirements.

* **GenBaB** ([Shi et al., TACAS 2025](https://arxiv.org/pdf/2405.21063.pdf)) enables branch-and-bound based verification for general nonlinear functions, achieving significant improvements on verifying neural networks with non-ReLU nonlinearties (such as Transformers), and enabling new applications that contain complicated nonlinear functions on the output of neural networks, such as [ML for AC Optimal Power Flow](https://github.com/AI4OPT/ml4acopf_benchmark).

* **Clip-and-Verify** ([Zhou et al., NeurIPS 2025](https://openreview.net/pdf?id=HuSSR12Yot)) efficiently handles linear constraints and can significantly reduce the number of subproblems handled during BaB. It consistently tightens bounds across multiple benchmarks, significantly accelerating challenging verification tasks from research on [provably stable neural network control systems](https://github.com/Verified-Intelligence/Two-Stage_Neural_Controller_Training).

```
@article{zhang2018efficient,
  title={Efficient Neural Network Robustness Certification with General Activation Functions},
  author={Zhang, Huan and Weng, Tsui-Wei and Chen, Pin-Yu and Hsieh, Cho-Jui and Daniel, Luca},
  journal={Advances in Neural Information Processing Systems},
  volume={31},
  pages={4939--4948},
  year={2018},
  url={https://arxiv.org/pdf/1811.00866.pdf}
}

@article{xu2020automatic,
  title={Automatic perturbation analysis for scalable certified robustness and beyond},
  author={Xu, Kaidi and Shi, Zhouxing and Zhang, Huan and Wang, Yihan and Chang, Kai-Wei and Huang, Minlie and Kailkhura, Bhavya and Lin, Xue and Hsieh, Cho-Jui},
  journal={Advances in Neural Information Processing Systems},
  volume={33},
  year={2020}
}

@article{salman2019convex,
  title={A Convex Relaxation Barrier to Tight Robustness Verification of Neural Networks},
  author={Salman, Hadi and Yang, Greg and Zhang, Huan and Hsieh, Cho-Jui and Zhang, Pengchuan},
  journal={Advances in Neural Information Processing Systems},
  volume={32},
  pages={9835--9846},
  year={2019}
}

@inproceedings{xu2021fast,
    title={{Fast and Complete}: Enabling Complete Neural Network Verification with Rapid and Massively Parallel Incomplete Verifiers},
    author={Kaidi Xu and Huan Zhang and Shiqi Wang and Yihan Wang and Suman Jana and Xue Lin and Cho-Jui Hsieh},
    booktitle={International Conference on Learning Representations},
    year={2021},
    url={https://openreview.net/forum?id=nVZtXBI6LNn}
}

@article{wang2021beta,
  title={{Beta-CROWN}: Efficient bound propagation with per-neuron split constraints for complete and incomplete neural network verification},
  author={Wang, Shiqi and Zhang, Huan and Xu, Kaidi and Lin, Xue and Jana, Suman and Hsieh, Cho-Jui and Kolter, J Zico},
  journal={Advances in Neural Information Processing Systems},
  volume={34},
  year={2021}
}

@InProceedings{zhang22babattack,
  title = 	 {A Branch and Bound Framework for Stronger Adversarial Attacks of {R}e{LU} Networks},
  author =       {Zhang, Huan and Wang, Shiqi and Xu, Kaidi and Wang, Yihan and Jana, Suman and Hsieh, Cho-Jui and Kolter, Zico},
  booktitle = 	 {Proceedings of the 39th International Conference on Machine Learning},
  volume = 	 {162},
  pages = 	 {26591--26604},
  year = 	 {2022},
}

@article{zhang2022general,
  title={General Cutting Planes for Bound-Propagation-Based Neural Network Verification},
  author={Zhang, Huan and Wang, Shiqi and Xu, Kaidi and Li, Linyi and Li, Bo and Jana, Suman and Hsieh, Cho-Jui and Kolter, J Zico},
  journal={Advances in Neural Information Processing Systems},
  year={2022}
}

@inproceedings{kotha2023provably,
 author = {Kotha, Suhas and Brix, Christopher and Kolter, J. Zico and Dvijotham, Krishnamurthy and Zhang, Huan},
 booktitle = {Advances in Neural Information Processing Systems},
 editor = {A. Oh and T. Neumann and A. Globerson and K. Saenko and M. Hardt and S. Levine},
 pages = {80270--80290},
 publisher = {Curran Associates, Inc.},
 title = {Provably Bounding Neural Network Preimages},
 url = {https://proceedings.neurips.cc/paper_files/paper/2023/file/fe061ec0ae03c5cf5b5323a2b9121bfd-Paper-Conference.pdf},
 volume = {36},
 year = {2023}
}

@inproceedings{zhou2024scalable,
  title={Scalable Neural Network Verification with Branch-and-bound Inferred Cutting Planes},
  author={Zhou, Duo and Brix, Christopher and Hanasusanto, Grani A and Zhang, Huan},
  booktitle={The Thirty-eighth Annual Conference on Neural Information Processing Systems},
  year={2024}
}

@inproceedings{shi2024genbab,
  title={Neural Network Verification with Branch-and-Bound for General Nonlinearities},
  author={Shi, Zhouxing and Jin, Qirui and Kolter, Zico and Jana, Suman and Hsieh, Cho-Jui and Zhang, Huan},
  booktitle={International Conference on Tools and Algorithms for the Construction and Analysis of Systems},
  year={2025}
}

@inproceedings{zhou2025clip,
  title={Clip-and-Verify: Linear Constraint-Driven Domain Clipping for Accelerating Neural Network Verification},
  author={Zhou, Duo and Chavez, Jorge and Chen, Hesun and Hanasusanto, Grani A and Zhang, Huan},
  booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
  year={2025}
}
```

Developers and Copyright
----------------------

Team leaders:
* Faculty: Huan Zhang (huan@huan-zhang.com), UIUC
* Student: Xiangru Zhong (xiangru4@illinois.edu), UIUC

Current developers (* indicates members of VNN-COMP 2026 team):
* \*Duo Zhou (duozhou2@illinois.edu), UIUC
* \*Lei Huang (leih5@illinois.edu), UIUC
* Hesun Chen (hesunc2@illinois.edu), UIUC (graduated)
* Haoyu Li (haoyuli5@illinois.edu), UIUC
* Ruize Gao (ruizeg2@illinois.edu), UIUC (graduated)
* Hao Cheng (haoc539@illinois.edu), UIUC (graduated)
* \*Yifei Li (yifei28@illinois.edu), UIUC
* \*Jingyi Wang (jingyi66@illinois.edu), UIUC
* \*Xuanle Li (xuanlel2@illinois.edu), UIUC
* \*Ashmit Dutta (ashmitd2@illinois.edu), UIUC
* \*Lingyin Zhang (emilyz5@illinois.edu), UIUC
* Taobo Liao (taobol2@illinois.edu), UIUC
* Robert Bates (rbates8@gatech.edu), Georgia Tech / VISS
* Ketan Bhardwaj (ketanbj@cc.gatech.edu), Georgia Tech / VISS
* Yanheng Zhuang (yzhua2@illinois.edu), UIUC
* Zhongyue Yang (ky23@illinois.edu), UIUC
* Jiuru Lin (jiurul2@illinois.edu), UIUC
* William Lu (willlu2@illinois.edu), UIUC

Past developers:
* Zhouxing Shi (zhouxingshichn@gmail.com), UCLA/UC Riverside
* Keyi Shen (keyis2@illinois.edu), UIUC (graduated, now at Georgia Tech)
* Jorge Chavez (jorgejc2@illinois.edu), UIUC
* Hongji Xu (hx84@duke.edu), Duke University (intern with Prof. Huan Zhang)
* Christopher Brix (brix@cs.rwth-aachen.de), RWTH Aachen University
* Hao Chen (haoc8@illinois.edu), UIUC
* Keyu Lu (keyulu2@illinois.edu), UIUC
* Kaidi Xu (kx46@drexel.edu), Drexel University
* Sanil Chawla (schawla7@illinois.edu), UIUC
* Linyi Li (linyi2@illinois.edu), UIUC
* Zhuolin Yang (zhuolin5@illinois.edu), UIUC
* Zhuowen Yuan (realzhuowen@gmail.com), UIUC
* Qirui Jin (qiruijin@umich.edu), University of Michigan
* Shiqi Wang (sw3215@columbia.edu), Columbia University
* Yihan Wang (yihanwang@ucla.edu), UCLA
* Jinqi (Kathryn) Chen (jinqic@cs.cmu.edu), CMU

α,β-CROWN is currently supported in part by the National Science Foundation (NSF; award 2331967, 2525287), the AI2050 program at Schmidt Science, the Virtual Institute for Scientific Software (VISS) at Georgia Tech, the University Research Program at Toyota Research Institute (TRI), a Mathworks research award, and an NSF CAREER award.

The team acknowledges the financial and advisory support (2021 - 2023) from Prof. Zico Kolter (zkolter@cs.cmu.edu), Prof. Cho-Jui Hsieh (chohsieh@cs.ucla.edu), Prof. Suman Jana (suman@cs.columbia.edu), Prof. Bo Li (lbo@illinois.edu), and Prof. Xue Lin (xue.lin@northeastern.edu) during the years 2021 - 2023.

Our library is released under the BSD 3-Clause license. A copy of the license is included [here](LICENSE).
