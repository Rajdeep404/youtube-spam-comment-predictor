from flask import Flask, request, render_template_string
import pickle

app = Flask(__name__)

# Load trained model
with open("model/spam_model.pkl", "rb") as f:
    model, vectorizer = pickle.load(f)

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>YouTube Spam Comment Detector</title>

    <style>
        body {
            margin: 0;
            padding: 0;
            font-family: 'Segoe UI', sans-serif;
            background: linear-gradient(120deg, #ff0000, #1c1c1c);
            height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
        }

        .card {
            background: white;
            width: 450px;
            padding: 30px;
            border-radius: 12px;
            box-shadow: 0 10px 25px rgba(0,0,0,0.3);
            text-align: center;
        }

        h1 {
            color: #ff0000;
            margin-bottom: 10px;
        }

        p {
            color: #555;
            font-size: 14px;
        }

        textarea {
            width: 100%;
            height: 100px;
            margin-top: 15px;
            padding: 10px;
            border-radius: 8px;
            border: 1px solid #ccc;
            font-size: 14px;
            resize: none;
        }

        button {
            margin-top: 20px;
            padding: 12px 25px;
            background: #ff0000;
            color: white;
            border: none;
            border-radius: 25px;
            cursor: pointer;
            font-size: 15px;
            transition: 0.3s;
        }

        button:hover {
            background: #cc0000;
        }

        .result {
            margin-top: 20px;
            padding: 12px;
            border-radius: 8px;
            font-weight: bold;
        }

        .spam {
            background: #ffe5e5;
            color: #cc0000;
        }

        .ham {
            background: #e6fff2;
            color: #006644;
        }

        footer {
            margin-top: 15px;
            font-size: 12px;
            color: #777;
        }
    </style>
</head>

<body>
    <div class="card">
        <h1>🚨 YouTube Spam Detector</h1>
        <p>Check whether a YouTube comment is Spam or Genuine using Machine Learning</p>

        <form method="POST">
            <textarea name="comment" placeholder="Paste YouTube comment here..." required></textarea>
            <br>
            <button type="submit">Analyze Comment</button>
        </form>

        {% if result %}
            <div class="result {{ css_class }}">
                {{ result }}
            </div>
        {% endif %}

        <footer>
            Built using NLP & Machine Learning
        </footer>
    </div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    css_class = ""

    if request.method == "POST":
        comment = request.form["comment"]
        vec = vectorizer.transform([comment])
        prediction = model.predict(vec)[0]

        if prediction == 1:
            result = "🚨 This comment is SPAM"
            css_class = "spam"
        else:
            result = "✅ This comment is NOT Spam"
            css_class = "ham"

    return render_template_string(HTML_PAGE, result=result, css_class=css_class)

if __name__ == "__main__":
    app.run(debug=True)
