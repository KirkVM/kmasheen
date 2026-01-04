# Git Setup Instructions

## Prerequisites
Make sure Git is installed. If not, download it from: https://git-scm.com/download/win

## Commands to Run

Once Git is installed and available in your terminal, run these commands:

```bash
# Initialize git repository (if not already initialized)
git init

# Add the remote repository
git remote add origin https://github.com/KirkVM/kmasheen.git

# Add all files
git add .

# Create initial commit
git commit -m "Initial commit: ML fitting project setup"

# Push to remote repository
git push -u origin main
```

**Note:** If your default branch is `master` instead of `main`, use:
```bash
git push -u origin master
```

Or rename your branch:
```bash
git branch -M main
git push -u origin main
```

