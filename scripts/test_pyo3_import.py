from boost_pred import BoostPred

model = BoostPred("models/tiny_regression.json")

print(model.predict([[1.0, 0.0], [5.0, 2.0]]))