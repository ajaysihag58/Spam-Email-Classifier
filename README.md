# 📧 Spam Email Classifier

A machine learning project that classifies emails as spam or legitimate (ham) using Natural Language Processing and Naive Bayes algorithm.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## ✨ Features

- **Text Classification**: Uses TF-IDF vectorization and Multinomial Naive Bayes
- **75% Accuracy**: Reliable performance on spam detection
- **Interactive Mode**: Test your own email texts in real-time
- **Large Dataset**: 132 sample emails (64 spam, 68 legitimate)
- **Bigram Analysis**: Captures spam phrases like "click here" and "act now"
- **Model Persistence**: Saves trained model for future use

## 📋 Requirements

- Python 3.8 or higher
- pandas
- numpy
- scikit-learn

## 🚀 Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/spam-email-classifier.git
cd spam-email-classifier
```

2. **Install required packages**
```bash
pip install -r requirements.txt
```

3. **Run the classifier**
```bash
python spam_classifier.py
```

## 📊 How It Works

1. **Data Preparation**: Uses 132 diverse sample emails (64 spam, 68 legitimate)
2. **Text Vectorization**: Converts emails to numerical features using TF-IDF with bigrams
3. **Model Training**: Trains a Multinomial Naive Bayes classifier
4. **Evaluation**: Achieves 75% accuracy with detailed metrics
5. **Testing**: Tests on new examples and provides interactive mode

## 💻 Usage

### Running the Program

Simply execute:
```bash
python spam_classifier.py
```

The program will:
1. Train the model on the sample dataset
2. Display performance metrics
3. Test on example emails
4. Enter interactive mode where you can test your own emails

### Interactive Mode

In interactive mode, you can type any email text to classify it:

```
Enter email text: Congratulations! You won a prize!
Prediction: SPAM
Confidence: 95.23%
```

Type 'quit' or 'q' to exit interactive mode.

## 📈 Model Performance

The classifier uses:
- **Algorithm**: Multinomial Naive Bayes
- **Feature Extraction**: TF-IDF with bigrams (1-2 word phrases)
- **Features**: 500 most important features
- **Accuracy**: 75% on test data
- **Dataset Size**: 132 emails (92 training, 40 testing)

### Sample Results

| Email Text | Prediction | Confidence |
|------------|------------|------------|
| "CLICK HERE NOW! You've won a million dollars!!!" | SPAM | 71.69% |
| "FREE VIAGRA! Order now and get 50% discount!" | SPAM | 70.97% |
| "Act now! Limited time offer on luxury watches!" | SPAM | 79.97% |
| "Hey, want to grab dinner tonight?" | HAM | 50.28% |
| "The quarterly report is ready for review" | HAM | 79.54% |
| "Can you send me the files we discussed?" | HAM | 73.03% |

## 📁 Files Generated

- `spam_classifier_model.pkl` - Trained classification model
- `vectorizer.pkl` - TF-IDF vectorizer for text processing

> **Note**: These files are generated when you run the program and are excluded from git via `.gitignore`

## 🔧 Extending the Project

You can improve this project by:
1. **More Data**: Use public datasets like [SMS Spam Collection](https://archive.ics.uci.edu/ml/datasets/sms+spam+collection)
2. **Better Algorithms**: Try SVM, Random Forest, or Deep Learning models
3. **More Features**: Add email metadata (sender, subject, time)
4. **Web Interface**: Build a Flask or Django web app
5. **Real-time Analysis**: Integrate with email clients
6. **Email Attachments**: Analyze attachment types and content

## 📸 Example Output

```
============================================================
SPAM EMAIL CLASSIFIER
============================================================

1. Loading dataset...
   Total emails: 132
   Spam emails: 64
   Ham emails: 68

2. Preparing data...
   Training samples: 92
   Testing samples: 40

3. Vectorizing text data (TF-IDF)...
   Feature dimensions: 500

4. Training Naive Bayes classifier...
   Training complete!

5. Evaluating model...
   Accuracy: 75.00%

============================================================
CLASSIFICATION REPORT
============================================================
              precision    recall  f1-score   support

         ham       0.70      0.90      0.79        21
        spam       0.85      0.58      0.69        19

    accuracy                           0.75        40
```

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Submit pull requests

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

Created as a machine learning practice project.

## 🙏 Acknowledgments

- scikit-learn documentation and community
- NLTK and NLP resources
- Open source machine learning community

---

⭐ If you found this project helpful, please give it a star!
