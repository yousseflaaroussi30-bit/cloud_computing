# scripts/train_model.py
from pyspark.sql import SparkSession
from pyspark.sql.functions import lead, col, lag
from pyspark.sql.window import Window
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import BinaryClassificationEvaluator
import time

print("🤖 Démarrage de l'entraînement du modèle ML...")

# Démarrer Spark
spark = SparkSession.builder \
    .appName("TrainStockModel") \
    .config("spark.sql.adaptive.enabled", "true") \
    .getOrCreate()

# Lire les données Parquet produites par le streaming
print("📁 Chargement des données Parquet...")
df = spark.read.parquet("data/aggregates")

print(f"📊 Nombre total d'enregistrements: {df.count()}")

if df.count() == 0:
    print("❌ Aucune donnée trouvée dans data/aggregates/")
    print("💡 Lancez d'abord le streaming pour générer des données")
    spark.stop()
    exit()

# Afficher un échantillon
print("🎯 Échantillon des données:")
df.show(10, False)

# Trier par symbole et fenêtre temporelle
print("🔄 Préparation des données pour ML...")
window_spec = Window.partitionBy("symbol").orderBy("window_start")

# Créer les features et labels
df_ml = df.withColumn("next_price_avg", lead("price_avg").over(window_spec))

# Filtrer les lignes sans valeur suivante (dernière fenêtre)
df_ml = df_ml.filter(col("next_price_avg").isNotNull())

# Label: 1 si le prix augmente, 0 sinon
df_ml = df_ml.withColumn("label", (col("next_price_avg") > col("price_avg")).cast("integer"))

# Remplacer les NULL dans price_stddev par 0
df_ml = df_ml.fillna(0, subset=["price_stddev"])

print("📈 Statistiques des labels:")
df_ml.groupBy("label").count().show()

# Features: prix moyen, volatilité, volume moyen
feature_cols = ["price_avg", "price_stddev", "volume_avg"]

print("🎯 Features utilisées:", feature_cols)

# Assembler les features
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

# Deux modèles à tester
lr = LogisticRegression(
    featuresCol="features", 
    labelCol="label", 
    maxIter=100,
    regParam=0.01
)

rf = RandomForestClassifier(
    featuresCol="features",
    labelCol="label",
    numTrees=50,
    maxDepth=10,
    seed=42
)

print("🧪 Entraînement de Logistic Regression...")

# Pipeline pour Logistic Regression
pipeline_lr = Pipeline(stages=[assembler, lr])

# Division train/test
train, test = df_ml.randomSplit([0.8, 0.2], seed=42)

print(f"📚 Données d'entraînement: {train.count()} lignes")
print(f"📝 Données de test: {test.count()} lignes")

# Entraîner le modèle
model_lr = pipeline_lr.fit(train)

# Prédictions
predictions_lr = model_lr.transform(test)

# Évaluation
evaluator = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderROC"
)

auc_lr = evaluator.evaluate(predictions_lr)
print(f"📊 Logistic Regression - AUC: {auc_lr:.4f}")

# Afficher les prédictions
print("🔍 Prédictions (Logistic Regression):")
predictions_lr.select("symbol", "price_avg", "label", "prediction", "probability").show(10, False)

# Matrice de confusion
print("📋 Matrice de confusion (Logistic Regression):")
predictions_lr.groupBy("label", "prediction").count().show()

print("🌲 Entraînement de Random Forest...")

# Pipeline pour Random Forest
pipeline_rf = Pipeline(stages=[assembler, rf])
model_rf = pipeline_rf.fit(train)
predictions_rf = model_rf.transform(test)
auc_rf = evaluator.evaluate(predictions_rf)

print(f"📊 Random Forest - AUC: {auc_rf:.4f}")

# Comparaison des modèles
print("\n" + "="*50)
print("🏆 COMPARAISON DES MODÈLES")
print("="*50)
print(f"🤖 Logistic Regression - AUC: {auc_lr:.4f}")
print(f"🌲 Random Forest - AUC: {auc_rf:.4f}")

if auc_rf > auc_lr:
    best_model = model_rf
    best_model_name = "RandomForest"
    print("🎯 Meilleur modèle: Random Forest")
else:
    best_model = model_lr  
    best_model_name = "LogisticRegression"
    print("🎯 Meilleur modèle: Logistic Regression")

# Sauvegarder le meilleur modèle
print("💾 Sauvegarde du modèle...")
best_model.write().overwrite().save("models/saved_model/stock_prediction_model")

print(f"✅ Modèle sauvegardé: models/saved_model/stock_prediction_model")

# Statistiques finales
print("\n📈 STATISTIQUES FINALES:")
print(f"• Total d'enregistrements: {df.count()}")
print(f"• Enregistrements pour ML: {df_ml.count()}") 
print(f"• Symboles uniques: {df.select('symbol').distinct().count()}")
print(f"• Période couverte: {df.agg({'window_start': 'min', 'window_end': 'max'}).collect()}")

print("\n🎉 ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS!")
print("💡 Vous pouvez maintenant utiliser le modèle pour des prédictions en temps réel")

spark.stop()
