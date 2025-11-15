from flask import Flask,render_template,request
import joblib

##load the model
model = joblib.load("diabetes.pkl")

##init the application
app = Flask(__name__)  ##main function which tells code to look for only in the deployment folder

##how to define the route
@app.route("/")
def home():
    return render_template("home.html")

# @app.route("/reviews")
# def reviews():
#     return " welcome to the review page. here are the reviews by our students"

# @app.route("/contacts")
# def contact():
#     return " please contact on 923456789 for course and batch details"

@app.route("/predict", methods = ['POST'])
def predict():
    data = [int(val) for val in request.form.values()]
    # print(type(data[0]))
    result = model.predict([data])

    if result[0] == 1:
        return "you have diabetes, please take care !!"
    # print(result[0])
    return f"You are fit and fine, enjoy your sweets !!"

app.run()

"""

http://127.0.0.1:5000

http : hyper text transfer protocol ==> there is a certain rule/protocol through which web app can be accesses
https : hyper text transfer protocol security

127.0.0.1 ==> local ip address , local means that only you can access from your computer
IP is the address if the computer connected to the internet

5000 : port number 
every computer has hundreds of ports and you need to specify port similar to as if you are 
specifying the flat no. after mentioning the address

"/" ==> "route" ==> when someone comes to us for delivering an item, we look for the delivery guy
this route acts as that delivery guy. 
And since in the above code we have not defined any route, that is why the server 
is not able to find any route and hence showing "NOT FOUND"

"""