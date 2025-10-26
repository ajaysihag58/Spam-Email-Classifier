"""
Spam Email Classifier
A machine learning model to detect and filter spam emails using scikit-learn
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import warnings
warnings.filterwarnings('ignore')

# Sample dataset - In real scenario, you'd load from a file


def create_sample_dataset():
    """Create a sample email dataset for demonstration"""
    spam_emails = [
        # Money/Prize scams
        "Congratulations! You've won a $1000 gift card. Click here to claim now!",
        "WINNER! You've won the lottery. Send us your bank details.",
        "Free money! Click this link to claim your prize!",
        "You have been selected for a special offer. Act now!",
        "Congratulations! You qualify for a loan of $50,000",
        "Free iPhone! Just complete this survey.",
        "CLAIM YOUR PRIZE NOW! You won $10,000 in our sweepstakes!",
        "You are the lucky winner of our grand prize draw!",
        "Cash prize waiting for you! Click to collect.",
        "WIN BIG! Enter now for a chance to win a million dollars!",

        # Urgent/Account scams
        "URGENT: Your account will be closed. Verify your information immediately!",
        "Your package is waiting. Pay shipping fee to receive it.",
        "Your computer has a virus! Download our antivirus now!",
        "ALERT: Suspicious activity detected on your account!",
        "Your payment has failed. Update your billing information now!",
        "Action required: Confirm your email address within 24 hours!",
        "Your account has been suspended. Click here to reactivate.",
        "Security notice: Your password will expire today!",
        "Verify your identity or lose access to your account!",
        "WARNING: Your subscription will be cancelled unless you act now!",

        # Get rich quick schemes
        "Get rich quick! Make $5000 per week working from home!",
        "Increase your income by 500% with this one trick!",
        "Make money fast with cryptocurrency! Guaranteed returns!",
        "Work from home and earn $10,000 per month!",
        "Financial freedom awaits! Join our exclusive program!",
        "Double your investment in 30 days guaranteed!",
        "Passive income opportunity! Make money while you sleep!",
        "Limited spots available for this wealth-building seminar!",
        "Earn thousands daily with this simple method!",
        "Get paid to work from home! No experience needed!",

        # Product spam
        "Lose 20 pounds in 2 weeks! Buy our miracle pill now!",
        "FREE VIAGRA! Order now and get 50% discount!",
        "Act now! Limited time offer on luxury watches!",
        "Amazing weight loss results guaranteed or your money back!",
        "Buy cheap medications online! No prescription required!",
        "Discount designer handbags! 90% off retail prices!",
        "Male enhancement pills - Results in just 7 days!",
        "Get the body you want with our fat burning solution!",
        "Replica watches that look exactly like the real thing!",
        "Lowest prices on brand name medications!",

        # Dating/Adult spam
        "Hot singles in your area want to meet you!",
        "Find your perfect match tonight! Join now for free!",
        "Beautiful women are waiting to chat with you!",
        "Lonely? Meet someone special this weekend!",
        "Adult entertainment for mature audiences only!",
        "Meet local singles in your area tonight!",
        "Dating site with thousands of verified profiles!",
        "Find love or fun - you decide! Sign up free!",

        # Phishing attempts
        "Dear friend, I am a prince and need your help transferring money.",
        "You have inherited a fortune from a distant relative!",
        "Help needed transferring funds. You'll receive 20% commission!",
        "Urgent business proposal. Reply for confidential details.",
        "I need your assistance with a financial transaction.",
        "Compensation fund approved in your name. Contact us immediately!",

        # Generic spam
        "Click here for the best deals online!",
        "Unsubscribe from all mailing lists with one click!",
        "You've been specially selected for this exclusive offer!",
        "Limited time only! This offer expires in 24 hours!",
        "Don't miss out on this incredible opportunity!",
        "Act fast! Only 5 spots remaining!",
        "Increase your credit score by 200 points instantly!",
        "Lowest mortgage rates! Refinance and save thousands!",
        "Debt consolidation - Reduce your payments by 50%!",
        "Get out of debt fast! Free consultation!",
    ]

    ham_emails = [
        # Work/Professional
        "Hi, let's meet for coffee tomorrow at 3pm",
        "The project deadline has been moved to next Friday",
        "Reminder: Team meeting scheduled for Monday at 10am",
        "Can you review the attached document and provide feedback?",
        "The conference has been rescheduled to next month",
        "Please find attached the report you requested",
        "Looking forward to our call on Thursday",
        "Meeting notes from yesterday's discussion are attached",
        "Quarterly review meeting invitation",
        "Thanks for your help with the presentation",
        "Could you send me the latest version of the proposal?",
        "Let's schedule a one-on-one meeting next week",
        "The client meeting went well. Here are the key takeaways.",
        "Please review the budget proposal and let me know your thoughts",
        "I've updated the project timeline based on our discussion",
        "Don't forget to submit your timesheet by Friday",
        "The training session is scheduled for next Tuesday at 2pm",
        "Can you provide an update on the current status?",
        "Let's touch base about the upcoming presentation",
        "I've shared the files in the team drive",

        # Personal
        "Happy birthday! Hope you have a wonderful day!",
        "Mom called, she wants you to call her back",
        "Lunch plans for Friday?",
        "How are you doing? Let's catch up soon!",
        "Thanks for inviting us to dinner. We had a great time!",
        "Can you pick up milk on your way home?",
        "The kids have soccer practice at 4pm today",
        "Remember we have dinner reservations at 7pm",
        "Did you see the game last night? What a finish!",
        "Looking forward to seeing you at the party!",
        "Hope you're having a great vacation!",
        "Congratulations on your new job! So happy for you!",
        "Let me know when you're free to hang out",
        "Thanks for helping me move last weekend",
        "Do you want to carpool to the event?",

        # Transactional/Legitimate business
        "Thank you for your purchase. Your order will arrive in 3-5 days",
        "Your monthly statement is now available online",
        "Your flight booking confirmation for May 5th",
        "The package you ordered has been delivered",
        "Your password has been successfully changed",
        "Your appointment is confirmed for 2pm tomorrow",
        "Your subscription will renew on the 15th of next month",
        "Receipt for your recent purchase at Store Name",
        "Your order has shipped and will arrive by Thursday",
        "Thank you for your payment. Here is your invoice.",
        "Your reservation is confirmed for 3 nights",
        "Your ticket has been booked. Check-in opens 24 hours before departure",
        "Your prescription is ready for pickup",
        "Your application has been received and is under review",
        "Your refund has been processed and will appear in 3-5 business days",

        # Notifications/Updates
        "New comment on your post",
        "Someone tagged you in a photo",
        "You have a new connection request",
        "Weekly summary of your activity",
        "Your report is ready to download",
        "System maintenance scheduled for this weekend",
        "New features have been added to your account",
        "Your trial period ends in 7 days",
        "Monthly newsletter from your favorite blog",
        "Event reminder: Webinar starts in 1 hour",

        # Educational/Informational
        "Here are the notes from today's class",
        "Assignment due date reminder for next Monday",
        "Course registration opens tomorrow at 9am",
        "Your grade has been posted for the recent exam",
        "Library book due date is approaching",
        "Study group meeting at the library this Saturday",
        "Professor office hours changed to Wednesday 2-4pm",
        "Scholarship application deadline is next month",
    ]

    emails = spam_emails + ham_emails
    labels = ['spam'] * len(spam_emails) + ['ham'] * len(ham_emails)

    return pd.DataFrame({'email': emails, 'label': labels})


def train_spam_classifier():
    """Train the spam classifier model"""
    print("=" * 60)
    print("SPAM EMAIL CLASSIFIER")
    print("=" * 60)

    # Create dataset
    print("\n1. Loading dataset...")
    df = create_sample_dataset()
    print(f"   Total emails: {len(df)}")
    print(f"   Spam emails: {len(df[df['label'] == 'spam'])}")
    print(f"   Ham emails: {len(df[df['label'] == 'ham'])}")

    # Prepare data
    print("\n2. Preparing data...")
    X = df['email']
    y = df['label']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"   Training samples: {len(X_train)}")
    print(f"   Testing samples: {len(X_test)}")

    # Vectorize text data
    print("\n3. Vectorizing text data (TF-IDF)...")
    vectorizer = TfidfVectorizer(
        max_features=500,
        stop_words='english',
        ngram_range=(1, 2),  # Use both single words and word pairs
        min_df=1,
        max_df=0.8
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    print(f"   Feature dimensions: {X_train_vec.shape[1]}")

    # Train model
    print("\n4. Training Naive Bayes classifier...")
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    print("   Training complete!")

    # Make predictions
    print("\n5. Evaluating model...")
    y_pred = model.predict(X_test_vec)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n   Accuracy: {accuracy * 100:.2f}%")

    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_test, y_pred))

    print("=" * 60)
    print("CONFUSION MATRIX")
    print("=" * 60)
    cm = confusion_matrix(y_test, y_pred)
    print(f"                Predicted")
    print(f"                Ham    Spam")
    print(f"Actual  Ham     {cm[0][0]}      {cm[0][1]}")
    print(f"        Spam    {cm[1][0]}      {cm[1][1]}")

    # Save model
    print("\n6. Saving model...")
    with open('spam_classifier_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    print("   Model saved as 'spam_classifier_model.pkl'")
    print("   Vectorizer saved as 'vectorizer.pkl'")

    return model, vectorizer


def predict_email(email_text, model, vectorizer):
    """Predict if an email is spam or ham"""
    email_vec = vectorizer.transform([email_text])
    prediction = model.predict(email_vec)[0]
    probability = model.predict_proba(email_vec)[0]

    return prediction, probability


def test_new_emails(model, vectorizer):
    """Test the model with new example emails"""
    print("\n" + "=" * 60)
    print("TESTING WITH NEW EMAILS")
    print("=" * 60)

    test_emails = [
        "Hey, want to grab dinner tonight?",
        "CLICK HERE NOW! You've won a million dollars!!!",
        "The quarterly report is ready for review",
        "FREE VIAGRA! Order now and get 50% discount!",
        "Can you send me the files we discussed in the meeting?",
        "Act now! Limited time offer on luxury watches!"
    ]

    for i, email in enumerate(test_emails, 1):
        prediction, probability = predict_email(email, model, vectorizer)
        spam_prob = probability[1] if prediction == 'spam' else probability[0]

        print(f"\nEmail {i}:")
        print(f"Text: \"{email}\"")
        print(f"Prediction: {prediction.upper()}")
        print(f"Confidence: {max(probability) * 100:.2f}%")
        print("-" * 60)


def interactive_mode(model, vectorizer):
    """Interactive mode to test custom emails"""
    print("\n" + "=" * 60)
    print("INTERACTIVE MODE")
    print("=" * 60)
    print("Enter an email text to classify (or 'quit' to exit)")

    while True:
        print("\n" + "-" * 60)
        user_input = input("Enter email text: ").strip()

        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Exiting interactive mode...")
            break

        if not user_input:
            print("Please enter some text!")
            continue

        prediction, probability = predict_email(user_input, model, vectorizer)

        print(f"\nPrediction: {prediction.upper()}")
        print(f"Confidence: {max(probability) * 100:.2f}%")
        print(f"  - Ham probability: {probability[0] * 100:.2f}%")
        print(f"  - Spam probability: {probability[1] * 100:.2f}%")


if __name__ == "__main__":
    # Train the model
    model, vectorizer = train_spam_classifier()

    # Test with example emails
    test_new_emails(model, vectorizer)

    # Interactive mode
    try:
        interactive_mode(model, vectorizer)
    except KeyboardInterrupt:
        print("\n\nProgram terminated by user.")

    print("\n" + "=" * 60)
    print("Thank you for using the Spam Email Classifier!")
    print("=" * 60)
