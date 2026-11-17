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
Then, in VSCode or whatever terminal you're using, run:
```
uv sync
uv run ipython kernel install --user --name=ml-f26-project --display-name="Python (ML-F26-Project)"
```
This will intialize the ipykernel.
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

## How branches and merging work

A branch is a separate line of work that doesn’t affect main until you merge it. The cycle looks like this:

Start from fresh main:
```
powershell
   git checkout main
   git pull
```
Make a branch for your task:
```
powershell
   git checkout -b ewan/add-baseline-model
```
Work and commit on that branch as many times as you like:
```
powershell
   git add src/models.py
   git commit -m "Add logistic regression baseline"
```
Push the branch (first time needs -u):
```
powershell
   git push -u origin ewan/add-baseline-model
```
Open a pull request (PR) on GitHub. You’ll see a yellow banner with `Compare & pull request`. A PR is a proposal to merge your branch into main, with a place for teammates to review and comment. \
Merge it. After a teammate approves, click `Merge pull` request on GitHub. For a group project, the default merge option is fine. You can then click `Delete` branch. \
Sync your local main:
```
powershell
   git checkout main
   git pull
```
Now your local main includes the merged work. Start your next task from step 2.  

Merging happens on GitHub, not locally. The PR button does the merge, which is why you rarely need to run git merge yourself.  

Keeping your branch current. If your branch lives for a few days and main moves ahead because teammates merged things, bring those changes into your branch:
```
powershell
git checkout main
git pull
git checkout ewan/add-baseline-model
git merge main
```
If two people changed the same lines, GitHub (or Git locally) will report a merge conflict. That’s the situation where you open the file, pick which version to keep, delete the <<<<<<< markers, then git add the file and git commit. It’s less scary than it sounds.  

Two things that save headaches:  

Run git status whenever you’re unsure. It tells you which branch you’re on and what’s changed.  
Keep branches small and short-lived so they rarely conflict. Merge often.  
