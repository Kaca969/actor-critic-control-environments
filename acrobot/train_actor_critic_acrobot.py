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
            nn.Linear(stanje_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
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
            nn.Linear(stanje_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, s):
        return self.fc(s).squeeze(-1)


def izaberi_akciju(politika: PolitikaMreza, stanje_np, akcija_dim: int, epsilon=0.0):
    if random.random() < epsilon:
        return (
            random.randint(0, akcija_dim - 1),
            torch.tensor(0.0),
            torch.from_numpy(np.asarray(stanje_np, dtype=np.float32)),
        )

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

    broj_epizoda = 3000
    maksimalni_koraci = 500
    gamma = 0.99
    stopa_ucenja_actor = 3e-4
    stopa_ucenja_critic = 1e-3
    prozor_za_prosek = 100
    ispis_na_koliko = 50
    PRAG_ZA_ZAUSTAVLJANJE = 15

    env = gym.make("Acrobot-v1")
    stanje_dim = env.observation_space.shape[0]
    akcija_dim = env.action_space.n

    politika = PolitikaMreza(stanje_dim, akcija_dim)
    kriticar = VrednostMreza(stanje_dim)
    opt_p = optim.Adam(politika.parameters(), lr=stopa_ucenja_actor)
    opt_v = optim.Adam(kriticar.parameters(), lr=stopa_ucenja_critic)

    nagrade_po_epizodi = []
    prosecne_nagrade = []
    brojac_stabilnih_ispisa = 0
    najbolja_nagrada = -float("inf")
    poslednji_epsilon = None

    for epizoda in range(broj_epizoda):
        epsilon = max(0.01, 0.2 - (epizoda / broj_epizoda) * 0.19)
        poslednji_epsilon = epsilon

        stanje, _ = env.reset(seed=seed + epizoda)
        log_verovi = []
        stanja_tensor = []
        indeksi_koraka = []
        nagrade = []
        ukupna_nagrada = 0.0

        for _ in range(maksimalni_koraci):
            akcija, log_ver, s_tensor = izaberi_akciju(politika, stanje, akcija_dim, epsilon)
            sledece_stanje, nagrada, terminated, truncated, _ = env.step(akcija)
            done = terminated or truncated

            nagrade.append(nagrada)

            if log_ver.item() != 0.0:
                log_verovi.append(log_ver)
                stanja_tensor.append(s_tensor)
                indeksi_koraka.append(len(nagrade) - 1)

            ukupna_nagrada += float(nagrada)

            stanje = sledece_stanje
            if done:
                break

        if len(log_verovi) > 0:
            povrati = diskontovani_povrati(nagrade, gamma)

            gubici_politike = []
            gubici_vrednosti = []

            for log_v, s, idx in zip(log_verovi, stanja_tensor, indeksi_koraka):
                V_s = kriticar(s)
                Gt = povrati[idx]
                target = Gt.to(V_s.device)
                advantage = target - V_s.detach()

                gubici_politike.append(-log_v * advantage)
                gubici_vrednosti.append(nn.functional.mse_loss(V_s, target))

            loss_politika = torch.stack(gubici_politike).mean()
            loss_vrednost = torch.stack(gubici_vrednosti).mean()

            opt_p.zero_grad()
            loss_politika.backward()
            nn.utils.clip_grad_norm_(politika.parameters(), max_norm=1.0)
            opt_p.step()

            opt_v.zero_grad()
            loss_vrednost.backward()
            nn.utils.clip_grad_norm_(kriticar.parameters(), max_norm=1.0)
            opt_v.step()

        nagrade_po_epizodi.append(ukupna_nagrada)
        prosek = float(np.mean(nagrade_po_epizodi[-prozor_za_prosek:]))
        prosecne_nagrade.append(prosek)

        if ukupna_nagrada > najbolja_nagrada:
            najbolja_nagrada = ukupna_nagrada

        if (epizoda + 1) % ispis_na_koliko == 0:
            print(f"Ep {epizoda + 1:4d} | avg={prosek:7.1f} | best={najbolja_nagrada:7.1f} | eps={poslednji_epsilon:.3f}")

            if prosek >= -120:
                brojac_stabilnih_ispisa += 1
            else:
                brojac_stabilnih_ispisa = 0

            if brojac_stabilnih_ispisa >= PRAG_ZA_ZAUSTAVLJANJE:
                break

    env.close()

    plt.figure(figsize=(14, 5))

    plt.subplot(1, 3, 1)
    plt.plot(nagrade_po_epizodi, alpha=0.3)
    plt.plot(prosecne_nagrade, linewidth=2)
    plt.axhline(y=-100, linestyle="--", alpha=0.5)
    plt.xlabel("Epizoda")
    plt.ylabel("Ukupna nagrada")
    plt.title("Actor-Critic (Acrobot-v1): nagrade")
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 2)
    broj_koraka = [-r for r in nagrade_po_epizodi]
    prosecni_koraci = [-r for r in prosecne_nagrade]
    plt.plot(broj_koraka, alpha=0.3)
    plt.plot(prosecni_koraci, linewidth=2)
    plt.axhline(y=100, linestyle="--", alpha=0.5)
    plt.xlabel("Epizoda")
    plt.ylabel("Broj koraka do terminacije")
    plt.title("Actor-Critic (Acrobot-v1): koraci")
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 3)
    if len(prosecne_nagrade) > 100:
        window = 50
        trend = [np.mean(prosecne_nagrade[max(0, i - window): i + 1]) for i in range(len(prosecne_nagrade))]
        plt.plot(trend, linewidth=2)
        plt.xlabel("Epizoda")
        plt.ylabel("Trend proseka")
        plt.title(f"Trend (prozor {window})")
        plt.grid(True, alpha=0.3)

    plt.tight_layout()

    output_path = "acrobot_rezultati.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()

    print("=" * 50)
    print("REZIME (Acrobot-v1)")
    print("=" * 50)
    print(f"Ukupno epizoda:    {len(nagrade_po_epizodi)}")
    print(f"Najbolja nagrada:  {najbolja_nagrada:.0f}")
    print(f"Finalni prosek:    {prosecne_nagrade[-1]:.1f}")
    print(f"Poslednji epsilon: {poslednji_epsilon:.3f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
