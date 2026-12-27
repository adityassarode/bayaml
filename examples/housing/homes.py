from bayaml import Project

homes = Project("homes.csv")
homes.auto("Estimate price with a random forest.")
prices = homes.context.get_predictions()
print(f"${prices[0]:,.0f}")
