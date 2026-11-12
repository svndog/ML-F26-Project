# ML-F26-Project
Final group project for STAT6655 Fall 2026 course at Utah State University

## Accessing the data
11/12/2026
Ewan: We should create a Google Drive or some sort of shared storage link to access the data and describe how to get it here.

## Pin dependencies
Ewan: Here I'll make a `requirements.txt` file so that everyone is running the same package versions, and we'll update it whenever someone adds a library.

## Setting up 
Ewan: Install Git then set identity once:
```
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```
Then login to GitHub on your computer.
Then clone the repo:
On repo page, click `Code` button, copy the URL, then in the terminal run:
```
   cd path/to/where/you/keep/projects
   git clone https://github.com/<owner>/<repo>.git
   cd <repo>
```
## Additional notes
What src/ is for

src (short for “source”) is where your reusable Python code lives, as .py files, as opposed to the exploratory work in notebooks. In an ML project that typically means things like:
```
data.py: functions to load and clean the dataset
models.py: model definitions or training functions
utils.py: helpers like plotting or metric calculations
```
Then your notebooks import from it instead of copy-pasting code:
```
python
from src.data import load_dataset
from src.models import train_baseline

df = load_dataset()
model = train_baseline(df)
```
(If the import fails, run Jupyter from the repo root, or add the root to your path.)

Why bother with this split in a group project:

No duplicated code. If three people each paste their own data-cleaning cell into their notebooks, you end up with three slightly different versions. One function in src/ means everyone uses the same one.
Easier collaboration. .py files merge and review cleanly in pull requests, while notebook JSON doesn’t.
Notebooks stay readable. They become the story (plots, results, commentary) while the heavy logic sits in src/.

It’s not required, and for a small project you can start with notebooks only and move code into src/ once you notice yourself copying it between notebooks.
