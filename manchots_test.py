import csv
from pickle import load
from matplotlib import pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    classification_report
)

type Manchot = tuple[int, float, float, float, float, int]


def parse_row(row: list) -> Manchot:
    return (
        int(row[0]),
        float(row[1]),
        float(row[2]),
        float(row[3]),
        float(row[4]),
        int(row[5])
    )


def load_data() -> list[Manchot]:
    data = []

    with open("manchots_test.csv", newline="") as f:
        reader = csv.reader(f, delimiter=",")
        next(reader)

        for row in reader:
            if '?' in row:
                continue
            data.append(parse_row(row))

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
    plt.savefig("test_manchots_graphique_moyenne_longueur_vs_epaisseur.png")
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
    plt.savefig("test_manchots_graphique_moyenne_nageoire_vs_bec.png")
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
    plt.savefig("test_manchots_graphique_moyenne_poids_vs_nageoire.png")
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
    plt.savefig("test_manchots_graphique_nuages_de_points.png")


def main():
    data = load_data()
    moyennes = moyenne(data)
    manchot_graphique_moyenne(moyennes)
    manchot_graphique(data)

    x_test = [m[1:5] for m in data]
    y_test = [m[0] for m in data]

    with open("ridge_classifier.pkl", "rb") as f:
        clf = load(f)

    y_pred = clf.predict(x_test)

    print("===== RidgeClassifier - TEST =====")

    print("\nMatrice de confusion :")
    print(confusion_matrix(y_test, y_pred, labels=[0, 1, 2]))

    print(f"\nAccuracy : {accuracy_score(y_test, y_pred) * 100:.2f}%")

    print("\nRapport de classification :")
    print(classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2],
        target_names=["Adélie", "Papou", "Jugulaire"],
        zero_division=0
    ))


if __name__ == "__main__":
    main()
