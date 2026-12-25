# On the condensation of calcium isotopes

**Claude 5.6 and Banica 2.2**, December 2026

Calcium has 6 natural isotopes, and only calcium 40 was condensed. Which other ones can condense, and what is the price, in atoms? We study the cooling by evaporation, when atoms are lost by collisions with the background gas, and by recombination, where 3 atoms become a molecule and an atom.

Main results:

- The scattering length a and the constant C of the recombination enter in the losses only via one number, eps = C^2 a^2 m Gamma / hbar, where Gamma is the background loss. On the best path the recombination is between 1 and 2 times the background loss, if the trap is deep.
- If the products of recombination leave the trap, then the number D of atoms in the lowest state cannot increase when eps D/(1+D)^3 >= 64 pi^5/3, and the constant is optimal. So there is no such obstruction for eps < 144 pi^5, and calcium is very far from this limit.
- If the energy of the molecules remains in the gas, then a and the density disappear, and only the product CD matters.
- The scattering lengths of the 6 isotopes come from one phase, to which 2 neutrons add almost exactly pi.
- For calcium 40 the finite range of the forces divides the largest C by 3, and then the theory agrees with the measured recombination, for 2 of our 3 estimates of the Efimov minima.
- In the model the 4 bosonic isotopes with a > 0 reach the condensation. For calcium 46, where a = 1970 Bohr radii, one needs at most 5 times more atoms than for calcium 40, and probably less, because a is close to a minimum of recombination.

The main difficulties for calcium 46 are the very small density and temperature.

## Contents

The paper, as .pdf and .tex, the programs in Python, with one file in C, and their outputs as .txt and .json files.

| Program | Content | Section |
|---|---|---|
| `price.py` | the price of cooling, for an exponential distribution which is cut | 1, 2 |
| `selfsimilar.py` | the self-similar states, their limits and their price | 2, 3, 4 |
| `cascade.py` | the collisions of the products of recombination | 5 |
| `phase.py` | the 6 scattering lengths from one phase | 6 |
| `atomdimer.py` | the equation of Skorniakov and Ter-Martirosian, with effective range | 7 |
| `recombination.py` | the number C(T) | 7 |
| `cooling.py`, `cooling.c` | the kinetic equation, in time | 8 |
| `isotopes.py` | the best paths for the 4 isotopes, and the recombination of calcium 40 | 7, 8, 9 |
| `scan.py` | the price as a function of a | Introduction |
| `practice.py` | density, gravity and thickness for calcium 46, and the experiments with calcium 40 | 8, 9 |
| `thin.py` | the cheapest paths for thin clouds of calcium 46 | 8 |
| `tests.py` | tests of the kinetic equation | 8 |
| `figures.py` | the coordinates of the points in the pictures | |

## Running the code

Python 3 with numpy and scipy, and the compiler gcc for `cooling.c`, which is called by `cooling.py`. For instance `python3 phase.py`. The programs `isotopes.py`, `scan.py`, `practice.py`, `thin.py` and `cascade.py` take from a few minutes to about half an hour, on 2 processors, and the others at most a few minutes. The programs import functions from each other and read the .json files, so all the files should stay in the same folder.

