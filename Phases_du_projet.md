# Phases du projet — Open Duck Mini v2 (C137-Univers)

Objectif : construire un Open Duck Mini v2 (≈ 42 cm, budget annoncé < 400 $) à partir de la documentation open source.
Cocher une case : remplacer `[ ]` par `[x]` (bouton crayon ✏️ sur GitHub).

---

## Phase 1 — Simulation (aucun achat)
But : voir le canard virtuel marcher avec la politique de marche fournie.

- [ ] Ordinateur Linux ou Windows avec écran (macOS : non garanti, dépendance `jax[cuda12]`)
- [ ] Installer Git et uv (https://docs.astral.sh/uv/)
- [ ] Cloner `Open_Duck_Playground` et `Open_Duck_Mini` dans un même dossier
- [ ] Lancer la simulation (voir commandes ci-dessous)
- [ ] Piloter le canard au clavier (flèches, A/E pour tourner)
- [ ] Noter les résultats dans le journal (section en bas)

Critère de réussite : le canard marche 30 s sans chute, en avançant et en tournant.

## Phase 2 — Approvisionnement
- [ ] Récupérer la nomenclature (BOM) officielle (lien dans README.md)
- [ ] Convertir en euros, choisir des fournisseurs européens
- [ ] Valider le budget total
- [ ] Commander servos, Raspberry Pi Zero 2W, IMU, batterie, visserie

## Phase 3 — Impression 3D
- [ ] Accès à une imprimante 3D (personnelle, fablab ou service en ligne)
- [ ] Lire `docs/print_guide.md`
- [ ] Imprimer les 37 pièces du dossier `print/` (PLA ; semelles en TPU)
- [ ] Contrôler l'ajustement des pièces

## Phase 4 — Électronique
- [ ] Configurer les servos (`docs/configure_motors.md`)
- [ ] Préparer le câblage (`docs/open_duck_mini_v2_wiring_diagram.png`)
- [ ] Installer le système sur le Raspberry Pi (dépôt `Open_Duck_Mini_Runtime`)
- [ ] Tester l'IMU et chaque servo séparément

## Phase 5 — Assemblage et mise en service
- [ ] Assemblage (`docs/assembly_guide.md` + guide Tnkr, plus complet)
- [ ] Calibrer les décalages des articulations
- [ ] Premier test debout, puis premiers pas
- [ ] Charger la politique de marche sur le robot

## Phase 6 (optionnelle) — Amélioration
- [ ] Entraîner sa propre marche (`Open_Duck_Playground`, GPU NVIDIA requis)
- [ ] Ajouter les fonctions d'expression (LED, son, caméra)

---

## Commandes — Phase 1

```bash
git clone https://github.com/C137-Univers/Open_Duck_Mini
git clone https://github.com/C137-Univers/Open_Duck_Playground
cd Open_Duck_Playground
uv run playground/open_duck_mini_v2/mujoco_infer.py -o ../Open_Duck_Mini/BEST_WALK_ONNX_2.onnx
```

Premier lancement : uv télécharge les dépendances (plusieurs minutes).

Commandes clavier (dans la fenêtre de simulation, clavier AZERTY) :

| Touche | Action |
|---|---|
| ↑ / ↓ | avancer / reculer |
| ← / → | pas de côté |
| A / E | tourner gauche / droite |
| P / M | accélérer / ralentir le rythme des pas |
| H | basculer en contrôle de la tête (les flèches bougent la tête) |

---

## Journal de projet
Format : date — phase — action — résultat

- 2026-12-01 — Organisation — forks créés, fichier des phases ajouté.
