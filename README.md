# Instructions

Our code currently supports only Linux.

## 1. Running on OpenSpiel-supported games

### Create a Python virtual environment
First, create a Python 3.8.12 virtual environment named `APCFRPlus` using Conda by running the following command:

```bash
conda create -n APCFRPlus python=3.8.12 -y
```

### Install dependencies
Next, install the required Python packages using the `requirements.txt` file:

```bash
conda activate APCFRPlus
pip install -r requirements.txt
```


### Run the script
Finally, run the script using the following command:

```bash
python run_openspiel.py
```

## 2. Running on HUNL Subgames

### Install the PDCFRPlus virtual environment
Refer to the [PDCFRPlus repository](https://github.com/rpSebastian/PDCFRPlus/tree/main) for instructions on installing a Python virtual environment named `PDCFRPlus`.

### Activate the virtual environment
Activate the `PDCFRPlus` virtual environment:

```bash
conda activate PDCFRPlus
```

### Replace PokerRL
Replace the `PokerRL` folder in `/home/your_user_name/anaconda3/envs/PDCFRPlus/lib/python3.8/site-packages` with the `PokerRL` folder from this repository.

### Run the script
Run the following script:

```bash
bash scripts/run_subgames.sh
```

Ensure all dependencies and paths are configured correctly.

---
If you have any questions or suggestions, feel free to provide feedback!
