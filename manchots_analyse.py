import csv
from matplotlib import pyplot as plt
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from pickle import dump

type Manchot = tuple[int, float, float, float, float, int]

def parse_row(row : list) -> Manchot:
    return int(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]), int(row[5])

def load() -> list[Manchot]:
    data = []
    with open("manchots.csv") as f:
        reader = csv.reader(f, delimiter=",")
        next(reader)
        for row in reader:
            if '?' in row:
                continue
            data.append(row)

    data = [parse_row(row) for row in data]
    return data


def calcul_moyenne_groupe(liste_manchots: list[Manchot]) -> Manchot:

    moyennes = [round(sum(colonne) / len(colonne), 2) for colonne in zip(*liste_manchots)]

    return (
        int(moyennes[0]),
        moyennes[1],
        moyennes[2],
        moyennes[3],
        moyennes[4],
        int(moyennes[5])
    )


def moyenne(data: list[Manchot]) -> list[Manchot]:
    adelie: list[Manchot] = []
    papou: list[Manchot] = []
    jugulaire: list[Manchot] = []

    for manchot in data:
        if manchot[0] == 0:
            adelie.append(manchot)
        elif manchot[0] == 1:
            papou.append(manchot)
        elif manchot[0] == 2:
            jugulaire.append(manchot)

    moyenne_adelie: Manchot = calcul_moyenne_groupe(adelie)
    moyenne_papou: Manchot = calcul_moyenne_groupe(papou)
    moyenne_jugulaire: Manchot = calcul_moyenne_groupe(jugulaire)

    print("Moyenne Adélie   :", moyenne_adelie)
    print("Moyenne Papou    :", moyenne_papou)
    print("Moyenne Jugulaire:", moyenne_jugulaire)

    return [moyenne_adelie, moyenne_papou, moyenne_jugulaire]

def manchot_graphique_moyenne(data: list[Manchot]) -> None:
    especes = {
        0: ("Adélie", "blue"),
        1: ("Papou", "orange"),
        2: ("Jugulaire", "green")
    }

    plt.figure(figsize=(8, 6))

    for esp_id, (nom, couleur) in especes.items():
        x = [m[1] for m in data if m[0] == esp_id]
        y = [m[2] for m in data if m[0] == esp_id]
        plt.scatter(x, y, label=nom, color=couleur, alpha=0.7)

    plt.title("Longueur vs Épaisseur du bec par espèce")
    plt.xlabel("Longueur du bec (mm)")
    plt.ylabel("Épaisseur du bec (mm)")
    plt.legend()
    plt.grid(True)
    plt.savefig("manchots_graphique_moyenne_longueur_vs_epaisseur.png")
    plt.close()

    plt.figure(figsize=(8, 6))

    for esp_id, (nom, couleur) in especes.items():
        x_bec = [m[1] for m in data if m[0] == esp_id]
        nageoire = [m[3] for m in data if m[0] == esp_id]
        plt.scatter(x_bec, nageoire, label=nom, color=couleur, alpha=0.7)

    plt.title("Taille des nageoires vs Bec")
    plt.xlabel("Longueur du bec (mm)")
    plt.ylabel("Longueur de la nageoire (mm)")
    plt.legend()
    plt.grid(True)
    plt.savefig("manchots_graphique_moyenne_nageoire_vs_bec.png")
    plt.close()

    plt.figure(figsize=(8, 6))

    for esp_id, (nom, couleur) in especes.items():
        nageoire = [m[3] for m in data if m[0] == esp_id]
        poids = [m[4] for m in data if m[0] == esp_id]
        plt.scatter(nageoire, poids, label=nom, color=couleur, alpha=0.7)

    plt.title("Poids vs Nageoires")
    plt.xlabel("Longueur de la nageoire (mm)")
    plt.ylabel("Poids (g)")
    plt.legend()
    plt.grid(True)
    plt.savefig("manchots_graphique_moyenne_poids_vs_nageoire.png")
    plt.close()

def manchot_graphique(data: list[Manchot]):
    especes = {
        0: ("Adélie", "blue", [], [], [], []),
        1: ("Papou", "orange", [], [], [], []),
        2: ("Jugulaire", "green", [], [], [], [])
    }

    for m in data:
        esp = m[0]
        especes[esp][2].append(m[1])
        especes[esp][3].append(m[2])
        especes[esp][4].append(m[3])
        especes[esp][5].append(m[4])

    plt.figure(figsize=(18, 5))

    plt.subplot(1, 3, 1)
    for esp_id, (nom, couleur, x_bec, y_bec, nageoire, poids) in especes.items():
        plt.scatter(x_bec, y_bec, label=nom, color=couleur, alpha=0.7)
    plt.title("Bec : Longueur vs Épaisseur")
    plt.xlabel("Longueur du bec (mm)")
    plt.ylabel("Épaisseur du bec (mm)")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 3, 2)
    for esp_id, (nom, couleur, x_bec, y_bec, nageoire, poids) in especes.items():
        plt.scatter(x_bec, nageoire, label=nom, color=couleur, alpha=0.7)
    plt.title("Nageoires vs Bec")
    plt.xlabel("Longueur du bec (mm)")
    plt.ylabel("Longueur de la nageoire (mm)")
    plt.legend()
    plt.grid(True)


    plt.subplot(1, 3, 3)
    for esp_id, (nom, couleur, x_bec, y_bec, nageoire, poids) in especes.items():
        plt.scatter(nageoire, poids, label=nom, color=couleur, alpha=0.7)
    plt.title("Poids vs Nageoires")
    plt.xlabel("Longueur de la nageoire (mm)")
    plt.ylabel("Poids (g)")
    plt.legend()
    plt.grid(True)
    plt.savefig("manchots_graphique_nuages_de_points.png")

def ridge_classifier() -> None | float:
    data = load()

    x = [m[1:5] for m in data]  # Les 4 caractéristiques
    y = [m[0] for m in data]  # L'espèce du manchot

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42
    )

    classifier = RidgeClassifier(alpha=1.0)

    classifier.fit(x_train, y_train)
    score = classifier.score(x_test, y_test)

    return score * 100

def decisionTree_classifier() -> None | float | int:
    data = load()

    x = [m[1:5] for m in data]  # Les 4 caractéristiques
    y = [m[0] for m in data]  # L'espèce du manchot

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42
    )

    classifier = DecisionTreeClassifier(min_samples_split=10)

    classifier.fit(x_train, y_train)
    score = classifier.score(x_test, y_test)

    return score * 100


def kneighbors_classifier() -> None | float | int:
    data = load()

    x = [m[1:5] for m in data]
    y = [m[0] for m in data]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42
    )

    classifier = KNeighborsClassifier(n_neighbors=5)

    classifier.fit(x_train, y_train)
    score = classifier.score(x_test, y_test)

    return score * 100

def evaluate_classifier(classifier, name):
    data = load()

    x = [m[1:5] for m in data]
    y = [m[0] for m in data]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42
    )

    classifier.fit(x_train, y_train)

    #RidgeClassifier a le plus grand % de prédiction correct en phase de test sur 25%
    if name == "RidgeClassifier":
        with open("ridge_classifier.pkl", "wb") as f:
            dump(classifier, f, protocol=5)
        print("Modèle RidgeClassifier exporté !")


    for nom, x_data, y_data in [
        ("ENTRAÎNEMENT", x_train, y_train),
        ("TEST", x_test, y_test)
    ]:
        y_pred = classifier.predict(x_data)

        print(f"\n===== {name} - {nom} =====")
        print("Matrice de confusion :")
        print(confusion_matrix(y_data, y_pred, labels=[0, 1, 2]))

        print(f"Accuracy : {accuracy_score(y_data, y_pred) * 100:.2f}%")
        print(classification_report(
            y_data, y_pred,
            labels=[0, 1, 2],
            target_names=["Adélie", "Papou", "Jugulaire"],
            zero_division=0
        ))


def main():
    data = load()
    #moyennes = moyenne(data)
    #manchot_graphique_moyenne(moyennes)
    #manchot_graphique(data)
    print("Score sur 25%: \n")
    print(f"Score de RidgeClassifier : {ridge_classifier() :.2f}%")
    print(f"Score de DecisionTreeClassifier : {decisionTree_classifier() :.2f}%")
    print(f"Score de KNeighborsClassifier : {kneighbors_classifier() :.2f}%\n")

    print("Évaluation des classificateurs :\n")

    evaluate_classifier(
        RidgeClassifier(alpha=1.0),
        "RidgeClassifier"
    )

    evaluate_classifier(
        DecisionTreeClassifier(min_samples_split=10),
        "DecisionTreeClassifier"
    )

    evaluate_classifier(
        KNeighborsClassifier(n_neighbors=5),
        "KNeighborsClassifier"
    )

if __name__ == "__main__":
    main()