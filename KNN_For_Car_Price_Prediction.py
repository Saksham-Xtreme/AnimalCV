{
  "nbformat": 4,
  "nbformat_minor": 0,
  "metadata": {
    "colab": {
      "provenance": [],
      "authorship_tag": "ABX9TyMaTylojUezdIpRNQD72BDR",
      "include_colab_link": true
    },
    "kernelspec": {
      "name": "python3",
      "display_name": "Python 3"
    },
    "language_info": {
      "name": "python"
    }
  },
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "view-in-github",
        "colab_type": "text"
      },
      "source": [
        "<a href=\"https://colab.research.google.com/github/Saksham-Xtreme/AnimalCV/blob/main/KNN_For_Car_Price_Prediction.py\" target=\"_parent\"><img src=\"https://colab.research.google.com/assets/colab-badge.svg\" alt=\"Open In Colab\"/></a>"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 8,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "P1RCk21-E3_g",
        "outputId": "f569464c-a2c6-4e04-8eb6-4973fd2267c4"
      },
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Predicted Price: 505000.0\n",
            "\n",
            "Nearest Neighbors:\n",
            "Year: [2012] Price: 520000 Distance: 1.0\n",
            "Year: [2015] Price: 600000 Distance: 2.0\n",
            "Year: [2010] Price: 500000 Distance: 3.0\n",
            "Year: [2005] Price: 400000 Distance: 8.0\n"
          ]
        }
      ],
      "source": [
        "# KNN Regression\n",
        "\n",
        "from sklearn.neighbors import KNeighborsRegressor\n",
        "\n",
        "# Dataset: Car Model Year and Price\n",
        "x = [[1990], [1992], [2000], [2005], [2010], [2012], [2015]]\n",
        "y = [200000, 220000, 350000, 400000, 500000, 520000, 600000]\n",
        "\n",
        "# Train KNN Regressor\n",
        "model = KNeighborsRegressor(n_neighbors=4)\n",
        "model.fit(x, y)\n",
        "\n",
        "# Predict price for a 2013 model\n",
        "prediction = model.predict([[2013]])\n",
        "\n",
        "print(\"Predicted Price:\", prediction[0])\n",
        "\n",
        "\n",
        "# Show nearest neighbors\n",
        "distance, indices = model.kneighbors([[2013]])\n",
        "\n",
        "print(\"\\nNearest Neighbors:\")\n",
        "\n",
        "for i in range(len(indices[0])):\n",
        "    index = indices[0][i]\n",
        "    dist = distance[0][i]\n",
        "\n",
        "    print(\n",
        "        \"Year:\", x[index],\n",
        "        \"Price:\", y[index],\n",
        "        \"Distance:\", dist\n",
        "    )\n"
      ]
    }
  ]
}