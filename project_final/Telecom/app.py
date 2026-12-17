from flask import (Flask, render_template, request, redirect, session,
                   url_for, send_file, flash)
import os
import io
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score)
from reportlab.pdfgen import canvas

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "app.db")

app = Flask(__name__)
app.secret_key = "churn-project-secret-key"


# ===============================
# DATABASE
# ===============================

def get_db():
    return sqlite3.connect(DB_PATH)


def init_db():
    con = get_db()
    cur = con.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        password TEXT,
        role TEXT
    )""")
    cur.execute("""
    CREATE TABLE IF NOT EXISTS predictions(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        tenure REAL,
        monthly REAL,
        contract INTEGER,
        internet INTEGER,
        senior INTEGER,
        partner INTEGER,
        result TEXT,
        probability REAL
    )""")
    # login / logout tracking (used by the admin panel "online members")
    cur.execute("""
    CREATE TABLE IF NOT EXISTS activity(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        login_time TEXT,
        last_seen TEXT,
        logout_time TEXT
    )""")
    con.commit()
    con.close()


init_db()

ONLINE_MINUTES = 15   # a member counts as "online" if seen in the last 15 min


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@app.before_request
def track_activity():
    """Refresh last_seen; kick the session out if an admin forced a logout."""
    act_id = session.get("act_id")
    if not act_id or request.endpoint == "static":
        return
    con = get_db()
    row = con.execute("SELECT logout_time FROM activity WHERE id=?",
                      (act_id,)).fetchone()
    if row is None or row[0] is not None:
        con.close()
        session.clear()
        return redirect(url_for("login"))
    con.execute("UPDATE activity SET last_seen=? WHERE id=?",
                (now_str(), act_id))
    con.commit()
    con.close()


# ===============================
# LOAD DATASET
# ===============================

data = pd.read_csv(os.path.join(BASE_DIR, "Data.csv"))
data = data.drop("customerID", axis=1)
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
data["TotalCharges"] = data["TotalCharges"].fillna(data["TotalCharges"].median())
data["Churn"] = data["Churn"].map({"Yes": 1, "No": 0})
data["Contract"] = data["Contract"].map({
    "Month-to-month": 0,
    "One year": 1,
    "Two year": 2
})

# Encode InternetService
data["InternetService"] = data["InternetService"].map({
    "No": 0,
    "DSL": 1,
    "Fiber optic": 2
})
data["Partner"] = data["Partner"].map({"Yes": 1, "No": 0})

data = data.dropna()

# TARGET
y = data["Churn"]

# FEATURES
FEATURES = [
    "tenure",
    "MonthlyCharges",
    "Contract",
    "InternetService",
    "SeniorCitizen",
    "Partner"
]
X = data[FEATURES]

# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# MODELS
# ===============================

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)

# fixed seed so the confusion matrix / feature importance are reproducible
rf_model = RandomForestClassifier(random_state=237)
rf_model.fit(X_train, y_train)

# ===============================
# METRICS
# ===============================

y_pred = rf_model.predict(X_test)

acc = round(accuracy_score(y_test, y_pred) * 100, 2)
prec = round(precision_score(y_test, y_pred) * 100, 2)
rec = round(recall_score(y_test, y_pred) * 100, 2)
f1 = round(f1_score(y_test, y_pred) * 100, 2)

# Confusion Matrices
cm_log = confusion_matrix(y_test, log_model.predict(X_test)).tolist()
cm_rf = confusion_matrix(y_test, rf_model.predict(X_test)).tolist()

# Feature importance
feature_names = list(X.columns)
feature_values = rf_model.feature_importances_.tolist()


# ===============================
# AUTH ROUTES
# ===============================

@app.route("/login", methods=["GET", "POST"])
def login():
    error = None

    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        con = get_db()
        user = con.execute(
            "SELECT * FROM users WHERE username=? AND password=?",
            (username, password)
        ).fetchone()

        if user:
            t = now_str()
            cur = con.execute(
                "INSERT INTO activity(username, login_time, last_seen) "
                "VALUES(?,?,?)", (user[1], t, t))
            con.commit()
            session["act_id"] = cur.lastrowid
        con.close()

        if user:
            session["user"] = user[1]
            session["role"] = user[3]
            if user[3] == "admin":
                return redirect(url_for("admin_panel"))
            return redirect(url_for("home"))

        error = "Invalid username or password"

    return render_template("login.html", error=error)


@app.route("/signup", methods=["GET", "POST"])
def signup():
    error = None

    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        con = get_db()
        exists = con.execute(
            "SELECT 1 FROM users WHERE username=?", (username,)
        ).fetchone()

        if exists:
            error = "Username already exists"
        else:
            con.execute(
                "INSERT INTO users(username, password, role) VALUES(?,?,?)",
                (username, password, "user")
            )
            con.commit()
            con.close()
            return redirect(url_for("login"))
        con.close()

    return render_template("signup.html", error=error)


@app.route("/logout")
def logout():
    act_id = session.get("act_id")
    if act_id:
        con = get_db()
        con.execute("UPDATE activity SET logout_time=? WHERE id=? "
                    "AND logout_time IS NULL", (now_str(), act_id))
        con.commit()
        con.close()
    session.clear()
    return redirect(url_for("login"))


# ===============================
# ADMIN ROUTES
# ===============================

@app.route("/admin")
def admin():
    if session.get("role") != "admin":
        return redirect(url_for("login"))

    con = get_db()
    users = con.execute("SELECT * FROM users").fetchall()
    chart_data = con.execute(
        "SELECT role, COUNT(*) FROM users GROUP BY role"
    ).fetchall()
    con.close()

    return render_template("admin.html", users=users,
                           chart_data=[list(r) for r in chart_data])


@app.route("/delete/<int:user_id>")
def delete_user(user_id):
    if session.get("role") != "admin":
        return redirect(url_for("login"))

    con = get_db()
    con.execute("DELETE FROM users WHERE id=?", (user_id,))
    con.commit()
    con.close()

    return redirect(url_for("admin"))


# ---------- ADMIN CONTROL PANEL ----------

def admin_only():
    return session.get("role") == "admin"


@app.route("/admin/panel")
def admin_panel():
    if not admin_only():
        return redirect(url_for("login"))

    con = get_db()
    cutoff = (datetime.now() - timedelta(minutes=ONLINE_MINUTES)
              ).strftime("%Y-%m-%d %H:%M:%S")

    online = con.execute(
        """SELECT a.id, a.username, COALESCE(u.role,'-'), a.login_time,
                  a.last_seen
           FROM activity a LEFT JOIN users u ON u.username=a.username
           WHERE a.logout_time IS NULL AND a.last_seen >= ?
           ORDER BY a.last_seen DESC""", (cutoff,)).fetchall()

    users = con.execute(
        """SELECT u.id, u.username, u.role,
                  (SELECT COUNT(*) FROM predictions p
                   WHERE p.username=u.username),
                  (SELECT MAX(login_time) FROM activity a
                   WHERE a.username=u.username)
           FROM users u ORDER BY u.id""").fetchall()

    predictions = con.execute(
        "SELECT username, tenure, monthly, result, probability "
        "FROM predictions ORDER BY id DESC LIMIT 15").fetchall()

    log = con.execute(
        "SELECT username, login_time, logout_time FROM activity "
        "ORDER BY id DESC LIMIT 15").fetchall()

    total_pred = con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    churn_pred = con.execute(
        "SELECT COUNT(*) FROM predictions WHERE result LIKE 'Churn%'"
    ).fetchone()[0]
    con.close()

    stats = {
        "users": len(users),
        "admins": sum(1 for u in users if u[2] == "admin"),
        "online": len(online),
        "predictions": total_pred,
    }
    return render_template(
        "admin_panel.html", me=session["user"], stats=stats, online=online,
        users=users, predictions=predictions, log=log,
        churn=churn_pred, safe=total_pred - churn_pred)


@app.route("/admin/role/<int:user_id>", methods=["POST"])
def admin_role(user_id):
    if not admin_only():
        return redirect(url_for("login"))
    con = get_db()
    u = con.execute("SELECT username, role FROM users WHERE id=?",
                    (user_id,)).fetchone()
    if u is None:
        flash("User not found.")
    elif u[0] == session["user"]:
        flash("You cannot change your own role.")
    else:
        new_role = "user" if u[1] == "admin" else "admin"
        con.execute("UPDATE users SET role=? WHERE id=?", (new_role, user_id))
        con.commit()
        flash(f"{u[0]} is now {new_role}.")
    con.close()
    return redirect(url_for("admin_panel"))


@app.route("/admin/reset/<int:user_id>", methods=["POST"])
def admin_reset(user_id):
    if not admin_only():
        return redirect(url_for("login"))
    new_pw = request.form.get("password", "").strip()
    if not new_pw:
        flash("Enter a new password first.")
        return redirect(url_for("admin_panel"))
    con = get_db()
    u = con.execute("SELECT username FROM users WHERE id=?",
                    (user_id,)).fetchone()
    if u:
        con.execute("UPDATE users SET password=? WHERE id=?",
                    (new_pw, user_id))
        con.commit()
        flash(f"Password reset for {u[0]}.")
    con.close()
    return redirect(url_for("admin_panel"))


@app.route("/admin/remove/<int:user_id>", methods=["POST"])
def admin_remove(user_id):
    if not admin_only():
        return redirect(url_for("login"))
    con = get_db()
    u = con.execute("SELECT username FROM users WHERE id=?",
                    (user_id,)).fetchone()
    if u is None:
        flash("User not found.")
    elif u[0] == session["user"]:
        flash("You cannot delete your own account.")
    else:
        con.execute("DELETE FROM users WHERE id=?", (user_id,))
        # end any open sessions of that user
        con.execute("UPDATE activity SET logout_time=? WHERE username=? "
                    "AND logout_time IS NULL", (now_str(), u[0]))
        con.commit()
        flash(f"Deleted user {u[0]}.")
    con.close()
    return redirect(url_for("admin_panel"))


@app.route("/admin/clear-history/<int:user_id>", methods=["POST"])
def admin_clear_history(user_id):
    if not admin_only():
        return redirect(url_for("login"))
    con = get_db()
    u = con.execute("SELECT username FROM users WHERE id=?",
                    (user_id,)).fetchone()
    if u:
        con.execute("DELETE FROM predictions WHERE username=?", (u[0],))
        con.commit()
        flash(f"Cleared prediction history of {u[0]}.")
    con.close()
    return redirect(url_for("admin_panel"))


@app.route("/admin/force-logout/<int:act_id>", methods=["POST"])
def admin_force_logout(act_id):
    if not admin_only():
        return redirect(url_for("login"))
    con = get_db()
    con.execute("UPDATE activity SET logout_time=? WHERE id=? "
                "AND logout_time IS NULL", (now_str(), act_id))
    con.commit()
    con.close()
    flash("Member logged out.")
    return redirect(url_for("admin_panel"))


@app.route("/history")
def history():
    if "user" not in session:
        return redirect(url_for("login"))

    con = get_db()
    rows = con.execute(
        "SELECT * FROM predictions WHERE username=? ORDER BY id DESC",
        (session["user"],)
    ).fetchall()
    con.close()

    return render_template("history.html", data=rows)


# ===============================
# PREDICTION ROUTE
# ===============================

@app.route("/", methods=["GET", "POST"])
def home():

    if "user" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":

        tenure = float(request.form["tenure"])
        MonthlyCharges = float(request.form["MonthlyCharges"])
        Contract = int(request.form["Contract"])
        InternetService = int(request.form["InternetService"])
        SeniorCitizen = int(request.form["SeniorCitizen"])
        Partner = int(request.form["Partner"])

        inputs = pd.DataFrame([[
            tenure,
            MonthlyCharges,
            Contract,
            InternetService,
            SeniorCitizen,
            Partner
        ]], columns=FEATURES)

        pred = rf_model.predict(inputs)[0]
        prob = rf_model.predict_proba(inputs)[0][1]
        prob_percent = round(prob * 100, 2)

        if pred == 1:
            label = "Churn ❌"
        else:
            label = "No Churn ✅"

        # ===============================
        # BUSINESS SUGGESTIONS
        # ===============================

        suggestions = []

        # High churn risk
        if prob > 0.75:
            suggestions.append("Provide special retention discount")
            suggestions.append("Assign dedicated customer success manager")

        # Medium churn risk
        elif prob > 0.50:
            suggestions.append("Offer loyalty reward program")
            suggestions.append("Send personalized engagement emails")

        # Contract-based suggestion
        if Contract == 0:
            suggestions.append("Promote long-term contract plans for stability")

        # Internet service issues
        if InternetService == 2 and prob > 0.4:
            suggestions.append("Improve fiber internet stability")

        # New customers
        if tenure < 6:
            suggestions.append("Provide welcome loyalty rewards")

        # Expensive plans
        if MonthlyCharges > 80:
            suggestions.append("Offer bundle pricing to reduce cost")

        # Senior customers
        if SeniorCitizen == 1:
            suggestions.append("Provide senior-friendly customer support")

        # Stable customer
        if prob < 0.30:
            suggestions.append("Customer is loyal — offer referral benefits")

        result = {
            "pred": label,
            "prob": prob_percent,
            "suggestions": suggestions
        }

        # SAVE PREDICTION HISTORY
        con = get_db()
        con.execute(
            """INSERT INTO predictions
               (username, tenure, monthly, contract, internet, senior,
                partner, result, probability)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (session["user"], tenure, MonthlyCharges, Contract,
             InternetService, SeniorCitizen, Partner, label, prob_percent)
        )
        con.commit()
        con.close()

        return render_template(
            "index.html",
            result=result,
            acc=acc,
            prec=prec,
            rec=rec,
            f1=f1,
            cm_log=cm_log,
            cm_rf=cm_rf,
            feature_names=feature_names,
            feature_values=feature_values
        )

    return render_template("index.html")


# ===============================
# SIMPLE SERVER-SIDE PDF (optional)
# ===============================

@app.route("/download")
def download():

    buffer = io.BytesIO()
    c = canvas.Canvas(buffer)

    c.setFont("Helvetica", 14)
    c.drawString(180, 750, "Customer Churn Prediction Report")

    c.setFont("Helvetica", 12)
    c.drawString(50, 700, "Model Performance")

    c.drawString(50, 670, f"Accuracy: {acc}%")
    c.drawString(50, 650, f"Precision: {prec}%")
    c.drawString(50, 630, f"Recall: {rec}%")
    c.drawString(50, 610, f"F1 Score: {f1}%")

    c.drawString(50, 570, "Confusion Matrix (Random Forest)")
    c.drawString(50, 550, f"TN: {cm_rf[0][0]}  FP: {cm_rf[0][1]}")
    c.drawString(50, 530, f"FN: {cm_rf[1][0]}  TP: {cm_rf[1][1]}")

    c.save()
    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name="churn_report.pdf",
        mimetype="application/pdf"
    )


# ===============================
# RUN
# ===============================
if __name__ == "__main__":
    app.run(debug=True)
