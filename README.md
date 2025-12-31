💬 Advanced Sentiment Analysis Web App
A user-friendly Streamlit web application that performs sentiment analysis on text comments using state-of-the-art Transformer models.
Users can upload CSV files, analyze sentiments, visualize results, search & filter comments, and download analyzed data — all in one place.
________________________________________
🚀 Live Demo
👉 [Deployed on Streamlit Cloud]
(Add your Streamlit app URL here after deployment)
________________________________________
✨ Features
•	📂 CSV Upload Support
•	🧠 Transformer-based Sentiment Analysis
•	🌍 English & Multilingual Models
•	🏷️ Custom Sentiment Labels
•	⚖️ Neutral Confidence Threshold Control
•	🔎 Search & Filter Comments
•	📊 Pie Chart with Percentages
•	⬇️ Download Filtered Results
•	🧭 Helpful Sidebar with Instructions
•	💻 Runs Fully in Browser (No Backend Needed)
________________________________________
📁 Input File Format
Upload a CSV file with at least one text column.
Example:
comment
I love this product!
The service was terrible
It was okay, nothing special
________________________________________
🛠️ Models Used
English
•	distilbert-base-uncased-finetuned-sst-2-english
Multilingual
•	cardiffnlp/twitter-xlm-roberta-base-sentiment
Models are loaded automatically based on user selection.
________________________________________
📘 How to Use
1.	Upload a CSV file
2.	Select the column containing text
3.	Choose language model (English / Multilingual)
4.	Customize sentiment labels (optional)
5.	Adjust neutral confidence threshold
6.	Click Analyze Sentiment
7.	Search, filter, visualize, and download results
________________________________________
📊 Output Columns
Column Name	Description
sentiment	Final sentiment label
confidence_score	Model confidence score
________________________________________
🧪 Example Output
comment	sentiment	confidence_score
I love this	Positive 😊	0.98
Bad service	Negative 😠	0.96
It’s fine	Neutral 😐	0.62
________________________________________
⚙️ Installation (Local)
pip install -r requirements.txt
streamlit run app.py
________________________________________
📦 Requirements
streamlit
transformers
torch
pandas
matplotlib
sentencepiece
________________________________________
☁️ Deployment
Deployed using Streamlit Community Cloud
No Docker, No API server required.
________________________________________
🔐 Privacy & Security
•	✅ No data is stored
•	✅ Files are processed in memory
•	✅ Everything runs locally or in Streamlit Cloud sandbox
________________________________________
📈 Future Enhancements
•	🔍 Auto language detection
•	📊 Time-series sentiment trends
•	🔐 User authentication
•	📄 PDF report export
•	⚡ Faster batch inference
________________________________________
🙌 Acknowledgements
•	Hugging Face Transformers
•	Streamlit
•	PyTorch
________________________________________
🧑‍💻 Author
Pratyush Gupta
(https://www.linkedin.com/in/pratyushg13/))
________________________________________
⭐ Support
If you like this project, give it a star ⭐
For issues or feature requests, open a GitHub issue.
