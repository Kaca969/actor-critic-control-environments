import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import matplotlib.pyplot as plt


class PolitikaMreza(nn.Module):
    def __init__(self, stanje_dim, akcija_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(stanje_dim, 128),
            nn.ReLU(),
            nn.Linear(128, akcija_dim),
            nn.Softmax(dim=-1)
        )

    def forward(self, s):
        return self.fc(s)


class VrednostMreza(nn.Module):
    def __init__(self, stanje_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(stanje_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, s):
        return self.fc(s).squeeze(-1)


def izaberi_akciju(politika, stanje_np):
    s = torch.from_numpy(np.asarray(stanje_np, dtype=np.float32))
    verovatnoce = politika(s)
    raspodela = torch.distributions.Categorical(verovatnoce)
    akcija = raspodela.sample()
    log_ver = raspodela.log_prob(akcija)
    return akcija.item(), log_ver, s


def diskontovani_povrati(nagrade, gamma):
    G = 0.0
    povrati = []
    for r in reversed(nagrade):
        G = r + gamma * G
        povrati.insert(0, G)

    povrati = torch.tensor(povrati, dtype=torch.float32)

    if len(povrati) > 1:
        povrati = (povrati - povrati.mean()) / (povrati.std() + 1e-8)

    return povrati


def main():
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    broj_epizoda = 1000
    maksimalni_koraci = 500
    gamma = 0.99
    stopa_ucenja = 1e-3
    prozor_za_prosek = 100
    ispis_na_koliko = 25
    PRAG_ZA_ZAUSTAVLJANJE = 10

    env = gym.make("CartPole-v1")
    stanje_dim = env.observation_space.shape[0]
    akcija_dim = env.action_space.n

    politika = PolitikaMreza(stanje_dim, akcija_dim)
    kriticar = VrednostMreza(stanje_dim)

    opt_p = optim.Adam(politika.parameters(), lr=stopa_ucenja)
    opt_v = optim.Adam(kriticar.parameters(), lr=stopa_ucenja)

    nagrade_po_epizodi = []
    prosecne_nagrade = []
    brojac_stabilnih_ispisa = 0

    for epizoda in range(broj_epizoda):
        stanje, _ = env.reset(seed=seed + epizoda)
        log_verovi = []
        stanja_tensor = []
        nagrade = []
        ukupna_nagrada = 0

        for _ in range(maksimalni_koraci):
            akcija, log_ver, s_tensor = izaberi_akciju(politika, stanje)
            sledece_stanje, nagrada, terminated, truncated, _ = env.step(akcija)
            done = terminated or truncated

            log_verovi.append(log_ver)
            stanja_tensor.append(s_tensor)
            nagrade.append(nagrada)
            ukupna_nagrada += nagrada

            stanje = sledece_stanje
            if done:
                break

        povrati = diskontovani_povrati(nagrade, gamma)

        gubici_politike = []
        gubici_vrednosti = []

        for log_v, Gt, s in zip(log_verovi, povrati, stanja_tensor):
            V_s = kriticar(s)
            target = Gt.to(V_s.device)
            advantage = target - V_s.detach()

            gubici_politike.append(-log_v * advantage)
            gubici_vrednosti.append(nn.functional.mse_loss(V_s, target))

        loss_politika = torch.stack(gubici_politike).sum()
        loss_vrednost = torch.stack(gubici_vrednosti).sum()

        opt_p.zero_grad()
        loss_politika.backward()
        nn.utils.clip_grad_norm_(politika.parameters(), max_norm=5.0)
        opt_p.step()

        opt_v.zero_grad()
        loss_vrednost.backward()
        nn.utils.clip_grad_norm_(kriticar.parameters(), max_norm=5.0)
        opt_v.step()

        nagrade_po_epizodi.append(ukupna_nagrada)
        prosek = np.mean(nagrade_po_epizodi[-prozor_za_prosek:])
        prosecne_nagrade.append(prosek)

        if (epizoda + 1) % ispis_na_koliko == 0:
            print(f"Epizoda {epizoda + 1}: {ukupna_nagrada:.0f} | Prosek({prozor_za_prosek})={prosek:.1f}")

            if ukupna_nagrada >= maksimalni_koraci and prosek >= maksimalni_koraci * 0.95:
                brojac_stabilnih_ispisa += 1
            else:
                brojac_stabilnih_ispisa = 0

            if brojac_stabilnih_ispisa >= PRAG_ZA_ZAUSTAVLJANJE:
                print(f"Trening zaustavljen na epizodi {epizoda + 1} zbog stabilnih performansi.")
                break

    env.close()

    plt.figure()
    plt.plot(nagrade_po_epizodi, label='Nagrada po epizodi', alpha=0.4)
    plt.plot(prosecne_nagrade, label=f'Prosek ({prozor_za_prosek})', linewidth=2)
    plt.xlabel("Epizoda")
    plt.ylabel("Ukupna nagrada")
    plt.title("Actor–Critic ucenje na CartPole-v1")
    plt.grid(True)
    plt.legend()
    plt.savefig("learning_curve.png", dpi=200, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
