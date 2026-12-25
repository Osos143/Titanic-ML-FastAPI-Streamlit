# Dataset (not distributed)

Place your authorized copy of the labeled Titanic training CSV here as `Titanic-Dataset.csv`. A compatible source is the [Kaggle Titanic competition training data](https://www.kaggle.com/competitions/titanic/data), subject to its terms. Use `train.csv`, not `test.csv`.

The expected schema is `PassengerId, Survived, Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked`. The model requires binary `Survived` labels. The preprocessing notebook expects the full schema. Do not commit the dataset unless you are authorized to redistribute it.
