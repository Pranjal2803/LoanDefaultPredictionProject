from flask import Flask, render_template, request
import pickle
app = Flask(__name__)
@app.route("/loandefault", methods=["GET", "POST"])
def loandefaultview():
    if request.method == "GET":
        return render_template("user_input.html")
    elif request.method == "POST":
        Gender = int(request.form["Gender"])
        Age = int(request.form["Age"])
        Income = int(request.form["Income"])
        LoanAmount = int(request.form["LoanAmount"])
        LoanTerm = int(request.form["LoanTerm"])
        CreditScore = int(request.form["CreditScore"])
        EmploymentStatus = int(request.form["EmploymentStatus"])
        MaritalStatus = int(request.form["MaritalStatus"])
        PreviousDefaults = int(request.form["PreviousDefaults"])

        model = pickle.load(open("trained_model.pkl", "rb"))
        prediction = model.predict([[Gender, Age, Income, LoanAmount, LoanTerm,
                                     CreditScore, EmploymentStatus, MaritalStatus, PreviousDefaults]])
        if prediction[0] == 1:
            result = "Loan will DEFAULT"
        else:
            result = "Loan will NOT default"
        return render_template("result.html", result=result)

if __name__ == "__main__":
    app.run(debug = True)
