# CONTEXTOR
The code for paper " CONTEXTOR: Contextualized High-order Contrastive Learning (ICML 2026)''.
![我的图片](./model.png)
# 1.Overview
The repository is organized as follows:

- `Data/` contains the datasets used in the paper;
- `Utils/` contains the processing functions and tools (e.g., negative sampling strategy functions…);
- `main.py` contains the training and testing code of 5-CV experiments on datasets;
- `model` contains the three body parts of the model, i.e., BioEncoder, HgnnEncoder, and Decoder.

# 2.Dependencies
- numpy>=2.3.4
- pandas>=2.3.3
- scikit-learn>=1.7.2
- torch>=2.3.1
- torch-geometric>=2.7.0

# 3.Example
Here we provide an examples of using CONTEXTOR to run 5-CV experiments, execute the following command:

`python main.py`
