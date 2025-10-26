# Quick Start Guide

## 🚀 Quick Start (3 Steps)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Classifier
```bash
python spam_classifier.py
```

### 3. Test Your Own Emails
When prompted in interactive mode, enter any email text to classify it.

---

## 🎯 What to Expect

The program will:
1. ✅ Load 132 sample emails
2. ✅ Train the model (takes ~1-2 seconds)
3. ✅ Show accuracy metrics (~75%)
4. ✅ Test with 6 example emails
5. ✅ Enter interactive mode for your tests

---

## 💡 Example Commands

### Test a suspicious email:
```
Enter email text: WINNER! Click here to claim your prize!
Prediction: SPAM
Confidence: 85.23%
```

### Test a normal email:
```
Enter email text: Can we schedule a meeting for tomorrow?
Prediction: HAM
Confidence: 78.45%
```

---

## 🐛 Troubleshooting

**Problem**: `ModuleNotFoundError: No module named 'sklearn'`  
**Solution**: Run `pip install -r requirements.txt`

**Problem**: Low accuracy or strange predictions  
**Solution**: This is expected with small dataset. Add more training data!

**Problem**: All emails classified the same  
**Solution**: Retrain by running the script again

---

## 📚 Next Steps

1. ✅ Try the interactive mode with your own emails
2. ✅ Look at the code to understand how it works
3. ✅ Read `CONTRIBUTING.md` to help improve the project
4. ✅ Star the repo if you found it useful! ⭐
