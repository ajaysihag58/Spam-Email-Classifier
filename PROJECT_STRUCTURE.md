# Project Structure

```
spam-email-classifier/
│
├── spam_classifier.py       # Main classifier script
├── requirements.txt         # Python dependencies
├── README.md               # Project documentation
├── LICENSE                 # MIT License
├── CONTRIBUTING.md         # Contribution guidelines
├── .gitignore             # Git ignore rules
│
├── spam_classifier_model.pkl   # Trained model (generated, not in git)
└── vectorizer.pkl             # TF-IDF vectorizer (generated, not in git)
```

## File Descriptions

### `spam_classifier.py`
Main Python script containing:
- `create_sample_dataset()`: Generates 132 sample emails
- `train_spam_classifier()`: Trains the Naive Bayes model
- `predict_email()`: Predicts if email is spam/ham
- `test_new_emails()`: Tests model with examples
- `interactive_mode()`: Interactive testing interface

### `requirements.txt`
Lists all Python package dependencies:
- pandas (data manipulation)
- numpy (numerical operations)
- scikit-learn (machine learning)

### `README.md`
Comprehensive project documentation including:
- Project overview
- Installation instructions
- Usage examples
- Performance metrics
- Contributing guidelines

### `.gitignore`
Excludes from version control:
- Python cache files (`__pycache__/`)
- Trained models (`*.pkl`)
- Virtual environments
- IDE settings

### `LICENSE`
MIT License - allows free use, modification, and distribution

### `CONTRIBUTING.md`
Guidelines for contributing to the project

## Generated Files

These files are created when you run the program:

- **spam_classifier_model.pkl**: Serialized trained Naive Bayes model
- **vectorizer.pkl**: Serialized TF-IDF vectorizer with learned vocabulary

## Dataset Structure

The sample dataset includes:
- **64 spam emails**: Money scams, urgent alerts, get-rich schemes, product spam
- **68 legitimate emails**: Work emails, personal messages, transactional emails
- **Total**: 132 emails split 70/30 for training/testing
