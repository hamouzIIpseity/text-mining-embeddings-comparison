# Text Mining et Word Embeddings : De TF-IDF à Word2Vec (CBOW & Skip-Gram)

Ce projet analyse et compare différentes techniques de représentation de documents textuels (embeddings) pour la classification et le clustering, en utilisant le dataset **BBC News**.

## 📊 Résultats et Analyse

L'étude comparative des architectures et des méthodes d'agrégation a permis de tirer les conclusions suivantes :
* **Architectures** : Comparaison entre **CBOW** (plus rapide, mieux pour les mots fréquents) et **Skip-gram** (plus lent, mais plus performant pour les mots rares).
* **Agrégation des vecteurs** : Analyse de l'impact des méthodes de **Moyenne** (*Mean*) vs **Somme** (*Sum*) pour transformer des vecteurs de mots en vecteurs de documents. La moyenne offre généralement une meilleure stabilité pour le clustering.
* **Clustering** : Les matrices de confusion montrent que l'approche par Word2Vec (particulièrement en mode moyenne) permet de regrouper efficacement les articles par thématiques (Business, Sport, Tech, etc.), surpassant les méthodes purement fréquentielles comme le TF-IDF dans la capture du contexte sémantique.
* **Visualisation** : L'utilisation de **UMAP** avec différents paramètres (`n_neighbors`) a permis d'identifier la structure locale et globale des clusters de documents de manière beaucoup plus précise que la simple ACP (PCA).

[Image: Matrice de confusion et clusters UMAP]

## 📝 Présentation du projet

Le projet se concentre sur le "Text Mining" moderne en explorant comment les ordinateurs comprennent le sens des mots. Le pipeline comprend :
1.  **Exploration sémantique** : Utilisation de modèles pré-entraînés (Word2Vec Google News) pour tester les analogies de mots (ex: Roi - Homme + Femme = Reine).
2.  **Prétraitement avancé** : Nettoyage complet (minuscules, ponctuation, stop-words) et **lemmatisation** via NLTK.
3.  **Entraînement de modèles** : Création de modèles Word2Vec personnalisés sur le corpus BBC News.
4.  **Réduction de dimension** : Comparaison entre méthodes linéaires (PCA) et non-linéaires (t-SNE, UMAP).
5.  **Évaluation** : Utilisation de K-Means pour valider la qualité des vecteurs générés.

## 🛠️ Technologies utilisées

* **Python 3**
* **Gensim** : Bibliothèque phare pour Word2Vec et FastText.
* **Scikit-Learn** : Pour le clustering (K-Means) et les métriques (Matrices de confusion).
* **NLTK** : Pour le traitement linguistique (tokenization, lemmatisation).
* **UMAP & t-SNE** : Pour la visualisation haute performance en 2D.
* **Pandas / NumPy** : Pour la manipulation des données.

## ⚙️ Installation

Assurez-vous d'avoir Python installé, puis installez les dépendances :

```bash
pip install gensim umap-learn nltk pandas scikit-learn matplotlib seaborn
