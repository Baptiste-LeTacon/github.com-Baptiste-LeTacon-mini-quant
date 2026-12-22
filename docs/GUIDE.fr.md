# Guide d'apprentissage

Ce guide suit l'ordre dans lequel les idées s'enchaînent. Pour chaque étape : l'idée, le fichier à lire,
puis un exercice. Commence par [le rapport interactif](index.html) pour voir où tout cela mène.

## 1. Le Sharpe est une estimation, pas un fait

Le ratio de Sharpe mesuré sur 5 ans comporte une grosse marge d'erreur, d'environ 1 / √(nombre d'années).
Sur 4 ans, un Sharpe de 0,5 a donc une erreur type de 0,5 : il pourrait très bien valoir zéro.

- **À lire :** `validation/sharpe_stats.py`, fonctions `sharpe_standard_error` et `probabilistic_sharpe_ratio`.
- **Exercice :** combien d'années faut-il pour prouver qu'un Sharpe de 0,5 est positif, avec 95 % de confiance ?
  Trouve d'abord à la main avec z = 1,645, puis vérifie avec `minimum_track_record_length`.

## 2. Essayer beaucoup, c'est gagner par hasard

Si tu testes 100 stratégies nulles, la meilleure sera environ 2,5 erreurs types au-dessus de zéro. Le
**Deflated Sharpe** compare donc ta stratégie à ce champion du hasard. La **PBO** pose une autre question : la
stratégie choisie sur une moitié des données finit-elle dans la mauvaise moitié du classement sur l'autre ?

- **À lire :** `expected_max_sharpe`, puis `validation/pbo.py`.
- **Exercice :** génère 200 séries de rendements aléatoires et passe-les à `deflate_best_trial`. Compare `psr` et `dsr`.

## 3. Un backtest rapide, mais vérifié

Le moteur événementiel avance jour par jour : il est lent mais difficile à tromper. Le moteur vectorisé est 45 à
80 fois plus rapide. On lui fait confiance parce qu'un test exige que les deux donnent la même courbe.

- **À lire :** `fast/engine.py` et `tests/test_fast_engine.py`.
- **Exercice :** double les frais dans `studies/run_lab.py`. Quelles familles souffrent le plus, et pourquoi ?

## 4. D'où vient la performance ?

Une régression sur les facteurs sépare le **bêta** (tu portes le risque du marché, ce qui s'achète pour presque
rien) de l'**alpha** (ce qui reste). Beaucoup de belles courbes ne contiennent que du bêta.

- **À lire :** `factors/analysis.py`, fonction `factor_regression`.
- **Exercice :** calcule l'alpha de la stratégie `trend_252|signed|ls|raw`.

## 5. Répartir le capital

Markowitz est optimal si l'on connaît les rendements futurs. Comme on ne les connaît pas, il amplifie les erreurs
d'estimation. La **risk parity** et le **HRP** renoncent à prévoir les rendements et répartissent le risque.

- **À lire :** `portfolio/optimizers.py`, puis `portfolio/hrp.py`.
- **Exercice :** avec deux actifs de volatilité 10 % et 20 %, quels poids donne la risk parity ? Réponse : 2/3 et 1/3.

## 6. Mesurer le risque

La **VaR à 99 %** est la perte dépassée un jour sur cent. Un bon modèle a le bon nombre de dépassements *et* ne les
regroupe pas pendant les crises. Le **GARCH** aide, car il sait que les jours agités se suivent.

- **À lire :** `risk/var.py` et `risk/garch.py`.
- **Exercice :** refais l'étude à 95 %. La loi normale est-elle toujours aussi mauvaise ?

## 7. Les options

**Black-Scholes** donne un prix pour une volatilité constante. En l'inversant sur les prix du marché, on trouve une
volatilité différente pour chaque prix d'exercice : c'est le *smile*. **Heston** l'explique avec une volatilité
elle-même aléatoire, qui monte quand le marché baisse (corrélation ρ négative).

- **À lire :** `options/black_scholes.py`, puis `options/heston.py`.
- **Exercice :** trace le smile avec ρ = 0, puis ρ = -0,7. Que devient la pente ?

## 8. Au cœur du marché

Un **carnet d'ordres** exécute d'abord le meilleur prix, puis le premier arrivé. Un teneur de marché y gagne la
fourchette, mais risque d'accumuler du stock. **Avellaneda-Stoikov** décale ses prix pour s'en débarrasser.

- **À lire :** `microstructure/order_book.py`, puis `microstructure/market_making.py`.
- **Exercice :** fais varier `gamma` (l'aversion au risque). Trace le gain moyen en fonction de l'écart-type.

## 9. Le machine learning, sans tricher

Pour prédire le rendement du mois prochain, chaque exemple regarde 21 jours dans le futur. Deux jours voisins ont donc
presque la même réponse. Si l'un sert à l'apprentissage et l'autre au test, le modèle a déjà vu la solution.
C'est une **fuite de données**. Sur des prix tirés au hasard, elle fait passer le score de 0,01 à 0,37.

- **À lire :** `ml/evaluation.py`, puis `ml/walk_forward.py` (regarde le calcul de `known`).
- **Exercice :** construis `make_panel` avec `horizon=1`, puis `horizon=63`, et passe-le à `leakage_report`. Pourquoi l'illusion grandit-elle ?

## 10. Quand les autres en savent plus que toi

Un teneur de marché gagne sur ceux qui échangent sans information et perd contre ceux qui en ont. Il ne peut pas les
distinguer, donc il élargit ses prix pour tous. C'est la **sélection adverse**. Dans le modèle de
**Glosten-Milgrom**, chaque ordre modifie son opinion, et le prix finit par révéler l'information.

- **À lire :** `microstructure/adverse_selection.py`.
- **Exercice :** avec 25 % de traders informés et une valeur de 90 ou 110, quel est l'écart de départ ? Réponse : 5.

## Pour l'expliquer en entretien

> « J'ai testé 292 stratégies sur 18 ans de données. Une par une, 97 semblaient significatives. Après correction pour
> le nombre d'essais, il n'en restait aucune, et la meilleure d'avant 2018 est passée d'un Sharpe de 1,0 à 0,2. »

> « J'ai aussi montré qu'un modèle mal évalué trouve du talent dans des prix aléatoires, avec un score de 0,37. Testé sur
> des périodes qu'il n'a pas vues, il retombe à 0,01. »

Sache justifier trois choix : pourquoi le Deflated Sharpe plutôt qu'un simple test t, pourquoi exécuter au lendemain
du signal, et pourquoi la liste des 30 ETF crée elle-même un biais.
