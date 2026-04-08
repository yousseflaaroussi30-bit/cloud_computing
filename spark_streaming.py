# scripts/spark_streaming_fixed.py
from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col, window, avg, stddev_samp, to_timestamp, round, udf, lit
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType, FloatType
from pyspark.ml import PipelineModel
import time

print("🔧 Initialisation de Spark avec ML...")

# Configuration Spark optimisée
spark = SparkSession.builder \
    .appName("FinanceLakeWithPredictions") \
    .config("spark.sql.adaptive.enabled", "true") \
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
    .config("spark.sql.streaming.stateStore.providerClass", 
            "org.apache.spark.sql.execution.streaming.state.HDFSBackedStateStoreProvider") \
    .config("spark.sql.streaming.minBatchesToRetain", "2") \
    .getOrCreate()

# Réduire les logs
spark.sparkContext.setLogLevel("ERROR")

print("✅ Spark session créée")

# ==================== CHARGEMENT DU MODÈLE ML ====================
print("🤖 Chargement du modèle ML...")
try:
    model_path = "models/saved_model/stock_prediction_model"
    model = PipelineModel.load(model_path)
    print(f"✅ Modèle ML chargé depuis: {model_path}")
    
    # Vérifier que le modèle existe
    print("📋 Étapes du modèle chargé:")
    for i, stage in enumerate(model.stages):
        print(f"  {i+1}. {type(stage).__name__}")
        
except Exception as e:
    print(f"❌ ERREUR CRITIQUE lors du chargement du modèle: {e}")
    print("💡 Assurez-vous d'avoir exécuté: python scripts/train_model.py")
    spark.stop()
    exit()

# ==================== UDF POUR EXTRACT PROBABILITY ====================
def extract_probability_udf(probability):
    """Extrait la probabilité de hausse depuis le vecteur de probabilité"""
    try:
        # Le vecteur de probabilité contient [prob_baisse, prob_hausse]
        return float(probability[1])
    except:
        return 0.5  # Valeur par défaut

extract_probability = udf(extract_probability_udf, FloatType())

# Schema des données Kafka
schema = StructType([
    StructField("symbol", StringType()),
    StructField("price", DoubleType()),
    StructField("volume", IntegerType()),
    StructField("timestamp", StringType())
])

print("🔌 Connexion à Kafka...")

# Lire depuis Kafka
kafka_df = spark.readStream.format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:9092") \
    .option("subscribe", "stocks") \
    .option("startingOffsets", "latest") \
    .option("failOnDataLoss", "false") \
    .load()

print("✅ Connecté à Kafka")

# Parser JSON
parsed = kafka_df.select(
    from_json(col("value").cast("string"), schema).alias("data")
).select(
    col("data.symbol"),
    col("data.price"),
    col("data.volume"),
    col("data.timestamp")
)

# Convertir timestamp
parsed_with_ts = parsed.withColumn("ts", to_timestamp(col("timestamp"))) \
    .drop("timestamp")

print("📊 Configuration de l'agrégation...")

# Agrégation par fenêtre
aggregated = parsed_with_ts \
    .withWatermark("ts", "30 seconds") \
    .groupBy(
        col("symbol"),
        window(col("ts"), "10 seconds", "5 seconds")
    ) \
    .agg(
        avg("price").alias("price_avg"),
        stddev_samp("price").alias("price_stddev"),
        avg("volume").alias("volume_avg")
    ) \
    .select(
        col("symbol"),
        col("window.start").alias("window_start"),
        col("window.end").alias("window_end"),
        col("price_avg"),
        col("price_stddev"),
        col("volume_avg")
    )

# ==================== FONCTION AMÉLIORÉE POUR LE SENTIMENT ====================
def analyze_market_sentiment(predictions_df):
    """Analyse détaillée du sentiment de marché avec logique corrigée"""
    
    # Statistiques de base
    total = predictions_df.count()
    hausse_count = predictions_df.filter(col("prediction") == 1.0).count()
    baisse_count = predictions_df.filter(col("prediction") == 0.0).count()
    ratio_hausse = hausse_count / total if total > 0 else 0
    
    # Confiance moyenne
    avg_confidence = predictions_df.agg(avg("prob_hausse")).collect()[0][0] or 0.5
    
    print("\n📊 ANALYSE DÉTAILLÉE DU MARCHÉ:")
    print("=" * 40)
    
    # ==================== LOGIQUE DE SENTIMENT CORRIGÉE ====================
    # Seuils plus précis avec zone neutre réduite
    if ratio_hausse > 0.60:
        sentiment = "🔥 TRÈS HAUSSIER"
        emoji = "🚀"
        color = "🟢"
    elif ratio_hausse > 0.55:
        sentiment = "📈 HAUSSIER" 
        emoji = "📈"
        color = "🟡"
    elif ratio_hausse > 0.45:
        sentiment = "⚖️  NEUTRE"
        emoji = "⚖️"
        color = "⚪"
    elif ratio_hausse > 0.40:
        sentiment = "📉 LÉGÈREMENT BAISSIER"
        emoji = "📉"
        color = "🟠"
    else:
        sentiment = "🐻 TRÈS BAISSIER"
        emoji = "🐻"
        color = "🔴"
    
    print(f"{color} SENTIMENT: {emoji} {sentiment}")
    print(f"📈 Ratio hausse: {ratio_hausse:.1%} ({hausse_count}/{total} symboles)")
    print(f"📉 Ratio baisse: {1-ratio_hausse:.1%} ({baisse_count}/{total} symboles)")
    print(f"🎯 Confiance moyenne: {avg_confidence:.1%}")
    
    # Analyse de la confiance
    if avg_confidence > 0.7:
        print("💪 FORTE CONFIANCE dans les prédictions")
    elif avg_confidence > 0.6:
        print("👍 BONNE CONFIANCE dans les prédictions") 
    else:
        print("⚠️  FAIBLE CONFIANCE - Prudence requise")
    
    return sentiment, ratio_hausse

# ==================== FONCTION DE PRÉDICTION ====================
def process_batch_with_predictions(df, epoch_id):
    """Fonction qui traite chaque batch avec prédictions ML"""
    try:
        count = df.count()
        
        if count > 0:
            print(f"\n" + "="*70)
            print(f"🎯 BATCH {epoch_id} - {count} enregistrements")
            print("="*70)
            
            # Afficher les données d'entrée
            print("📥 DONNÉES ENTRANTES:")
            df.show(5, False)
            
            # ==================== PRÉDICTIONS ML ====================
            print("\n🤖 APPLICATION DU MODÈLE ML...")
            
            # Préparer les données (remplacer les NULL)
            df_ml = df.fillna(0, subset=["price_stddev"])
            
            # Faire les prédictions
            print("🔮 Calcul des prédictions...")
            predictions = model.transform(df_ml)
            
            # Extraire les probabilités
            predictions_with_prob = predictions.withColumn(
                "prob_hausse", 
                extract_probability(col("probability"))
            )
            
            # ==================== AFFICHER LES RÉSULTATS ====================
            print("\n📊 RÉSULTATS DES PRÉDICTIONS:")
            print("-" * 50)
            
            # Afficher les prédictions avec toutes les colonnes importantes
            predictions_with_prob.select(
                "symbol",
                round("price_avg", 2).alias("prix_moyen"),
                round("price_stddev", 2).alias("volatilite"), 
                "prediction",
                round("prob_hausse", 3).alias("prob_hausse")
            ).orderBy(col("prob_hausse").desc()).show(20, False)
            
            # ==================== ANALYSE DU SENTIMENT AMÉLIORÉE ====================
            sentiment, ratio_hausse = analyze_market_sentiment(predictions_with_prob)
            
            # ==================== TOP OPPORTUNITÉS ====================
            print("\n🏆 TOP 3 - MEILLEURES OPPORTUNITÉS DE HAUSSE:")
            top_opportunities = predictions_with_prob.filter(col("prediction") == 1.0) \
                .select("symbol", "price_avg", "prob_hausse") \
                .orderBy(col("prob_hausse").desc()) \
                .limit(3)
            
            if top_opportunities.count() > 0:
                top_opportunities.show(truncate=False)
            else:
                print("Aucune opportunité de hausse identifiée")
            
            # Top risques (forte probabilité de baisse)
            print("\n⚠️  TOP 3 - RISQUES DE BAISSE:")
            top_risks = predictions_with_prob.filter(col("prediction") == 0.0) \
                .filter(col("prob_hausse") < 0.3) \
                .select("symbol", "price_avg", "prob_hausse") \
                .orderBy(col("prob_hausse").asc()) \
                .limit(3)
            
            if top_risks.count() > 0:
                top_risks.show(truncate=False)
            else:
                print("Aucun risque majeur identifié")
                
            print("="*70)
            print(f"✅ BATCH {epoch_id} TRAITÉ AVEC SUCCÈS")
            print("="*70)
            
    except Exception as e:
        print(f"❌ ERREUR dans le batch {epoch_id}: {str(e)}")
        import traceback
        traceback.print_exc()

# ==================== STREAMS ====================

print("💾 Configuration de l'écriture Parquet...")
# Stream d'écriture vers Parquet
parquet_query = aggregated.writeStream \
    .outputMode("append") \
    .format("parquet") \
    .option("path", "data/aggregates") \
    .option("checkpointLocation", "logs/checkpoints/parquet_checkpoint") \
    .start()

print("✅ Écriture Parquet configurée")

print("🚀 Démarrage du streaming AVEC PRÉDICTIONS ML...")
# Stream principal AVEC PRÉDICTIONS
ml_query = aggregated.writeStream \
    .outputMode("update") \
    .foreachBatch(process_batch_with_predictions) \
    .option("checkpointLocation", "logs/checkpoints/ml_checkpoint") \
    .start()

print("📊 Démarrage du stream console (debug)...")
# Stream console pour debug (sans ML)
console_query = aggregated.writeStream \
    .outputMode("update") \
    .format("console") \
    .option("truncate", False) \
    .option("checkpointLocation", "logs/checkpoints/console_checkpoint") \
    .start()

print("\n🎉 SYSTÈME COMPLET DÉMARRÉ!")
print("📁 Données sauvegardées: data/aggregates")
print("🤖 Prédictions ML: ACTIVÉES")
print("📊 Monitoring: ACTIVÉ")
print("⏳ En attente des données Kafka...")
print("⏹️  Ctrl+C pour arrêter")

# Attendre la terminaison
spark.streams.awaitAnyTermination()
