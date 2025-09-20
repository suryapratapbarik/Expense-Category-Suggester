import numpy as np
import gradio as gr
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# --- Model and Category Setup (runs only once on script startup) ---

print("Initializing expense categorization model...")
# 1. Load a pre-trained sentence-transformer model.
# 'all-MiniLM-L6-v2' is a good model for semantic similarity tasks.
model = SentenceTransformer('all-MiniLM-L6-v2')
print("Model loaded successfully.")

# 2. Define the expense categories with descriptive phrases.
categories = {
    "Food": "Eating out, restaurants, meals, fast food, lunch, dinner, breakfast, cafe, takeout, food delivery, Zomato, Swiggy, brunch, snacks, bakery",
    "Drinks": "Coffee shop, tea, juice, beverages, bar, pub, drinks, Starbucks, soft drinks, alcohol, cocktails, mocktails, smoothies, water bottles",
    "Groceries": "Supermarket, groceries, fresh produce, fruits, vegetables, meat, dairy, eggs, bread, pantry staples, household supplies, cleaning products, local market",
    "Bills": "Utility bills, electricity, water, internet bill, phone bill, mobile recharge, DTH, gas bill, credit card payment, rent, subscription fees",
    "Shopping": "Clothing, apparel, shoes, accessories, electronics, gadgets, online shopping, Amazon, Flipkart, Myntra, retail stores, mall, home goods, furniture, books",
    "Entertainment": "Movies, cinema, concerts, shows, events, streaming services, Netflix, Amazon Prime, Hotstar, Spotify, video games, bowling, amusement parks, hobbies",
    "Transfer": "Bank transfer, sending money, receiving money, UPI, IMPS, NEFT, RTGS, Google Pay, PhonePe, Paytm, peer-to-peer payment, account credit, account debit",
    "Travel": "Flights, airline tickets, hotels, accommodation, Airbnb, train tickets, bus tickets, vacation, holiday, taxi fare, ride-sharing, Uber, Ola, auto rickshaw, public transport, metro",
    "Fuel": "Gas station, petrol, diesel, CNG, vehicle fuel, gasoline, Indian Oil, HP, Shell, car fuel, bike fuel",
    "Health": "Doctor's visit, consultation fee, pharmacy, medicine, prescriptions, hospital bills, medical tests, lab reports, health insurance premium, dental care, eye care, wellness",
    "EMI": "Equated Monthly Installment, EMI, loan payment, mortgage, car loan, personal loan, home loan, financing, monthly payments on a purchase",
    "Investment": "Stocks, mutual funds, SIP, savings account deposit, financial investments, trading, cryptocurrency, bonds, fixed deposit, retirement plan, insurance policy"
}

category_names = list(categories.keys())
category_descriptions = list(categories.values())

# 3. Generate embeddings for the category descriptions.
print("Generating embeddings for categories...")
category_embeddings = model.encode(category_descriptions)
print("Category embeddings are ready.\n")


# --- Gradio Function ---

def categorize_expenses(expense_titles_str: str) -> str:
    """
    Takes a string of expense titles (one per line), categorizes them,
    and returns a formatted string of the results.
    """
    if not expense_titles_str or not expense_titles_str.strip():
        return "Please enter at least one expense title."

    # Split the input string by newlines and remove any empty or whitespace-only lines.
    expense_titles = [title.strip() for title in expense_titles_str.split('\n') if title.strip()]
    
    if not expense_titles:
        return "No valid expense titles entered."

    # Generate embeddings for the user's expense titles.
    expense_embeddings = model.encode(expense_titles)

    results = []
    # Calculate cosine similarity and find the best match for each expense.
    for i, expense_title in enumerate(expense_titles):
        expense_embedding = expense_embeddings[i].reshape(1, -1)
        similarities = cosine_similarity(expense_embedding, category_embeddings)
        best_match_index = np.argmax(similarities)
        suggested_category = category_names[best_match_index]
        results.append(f"'{expense_title}'  -->  {suggested_category}")

    return "\n".join(results)

# --- Gradio Interface ---

if __name__ == "__main__":
    # Define the Gradio interface
    iface = gr.Interface(
        fn=categorize_expenses,
        inputs=gr.Textbox(
            lines=10,
            placeholder="Enter expense titles, one per line...\n\nExample:\nStarbucks Coffee\nMonthly Netflix Subscription\nZomato Food Delivery\nUBER ride to airport"
        ),
        outputs=gr.Textbox(
            lines=10,
            label="Suggested Categories",
            interactive=False
        ),
        title="AI Expense Categorizer",
        description="Enter your expense titles below (one per line). The AI will analyze the text and suggest a category for each from your predefined list. This works by understanding the *meaning* of the expense, not just keywords.",
        allow_flagging="never",
        examples=[
            ["Flight to Delhi\nAmazon purchase for new headphones\nVodafone bill payment"],
            ["Weekly grocery shopping at BigBasket\nIndian Oil Petrol\nHome Loan EMI"],
            ["Investment in Nifty 50 Index Fund\nApollo Pharmacy medicines\nMoney transfer to friend"]
        ]
    )
    
    print("Launching Gradio UI... Access it at the URL provided.")
    # Launch the web UI
    iface.launch()
