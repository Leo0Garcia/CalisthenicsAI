# Form tips

After each hold the app says one thing. The sentences are written in advance
(`web/tips.js`), and fixed rules pick one (`web/form.js`). Nothing is generated, so every
sentence can be checked before anyone reads it. Only holds from the current session count.

## How a tip is picked

The first of these that fits is shown:

1. One-arm skills, iron cross and maltese: a safety note, and nothing else.
2. Both arms clearly bent (for a human flag, the arm with the lower hand): the tip for that.
3. The camera hid part of the body: where to move it.
4. The version is unclear: nothing more is said, because the other faults depend on it.
5. The shape could not be judged from there: where to film the next one.
6. Another clear fault: hips low or high, bent knees, low legs, or a bend at the hips.
7. Seen from the side, a full hold might be a straddle: "Legs apart?", with where to film.
8. Nothing stood out, with a suggestion of what to work on.
9. Enough steady holds this session: what to try next.

A fault counts when it is large (25 degrees for a bend, 20 for a tilt), lasts for 80% of the
time and was seen for at least 60% of the hold. Elbows and knees have to be bent on both
sides, because the pose model often draws one straight arm as bent.

## What it cannot know

- It cannot see a rounded or arched back, the shoulder blades, the grip or pain, so it says
  "nothing stood out from this angle" and never that a hold was perfect.
- It cannot see a wall behind a handstand, so it never suggests a harder handstand.
- It never judges or praises an iron cross, maltese or one-arm skill. A mistake there could
  tell someone to try something dangerous.
- The hold times are coaching habit. No study was found that tests any of them, and coaches
  disagree: 10 to 60 seconds for a tuck. For the back lever the app gives no number.
- The sources suggest judging readiness over several days. The app only knows one session, so
  the sentence asks whether it has felt easy for a few weeks and nothing hurts.
- **No coach or physio has reviewed these tips.** They are paraphrased from the pages below,
  and each was compared with its source a second time.

## Where they come from

| Tip | Sources | Kind |
|---|---|---|
| Limits for bends and tilts: over 20 degrees off level is a medium fault, over 15 to 30 degrees of elbow bend is a medium fault | [Men's gymnastics code 2025-2028, unofficial French copy](https://www.ffgym.fr/download/6787cc06faef16c97b8b4567/Document%20non%20officiel_contenu%20du%20Code%20de%20Pointage%20GAM%202025-2028.pdf) | Judging rules |
| Planche: arms, lean, hip height, and 4 holds of 15, 10 and 8 seconds | [FitCraft](https://getfitcraft.com/guides/planche), [GymnasticBodies](https://www.gymnasticbodies.com/exercises/tuck-planche/), [FitnessVolt](https://fitnessvolt.com/calisthenics/planche/) | Coaches |
| Front lever: arms, hips, and 15, 10, 10 and 8 seconds | [FitCraft](https://getfitcraft.com/guides/front-lever), [FitnessVolt](https://fitnessvolt.com/front-lever-guide/), [FitBudd](https://www.fitbudd.com/insights/front-lever-progression), [Nishaana](https://nishaana.com/blog/front-lever-progression/) | Coaches and guides |
| Back lever: level line, hips, slow entry | [Gymnastics federation age-group manual](https://www.gymnastics.sport/site/pages/education/agegroup-mag-manual-e.pdf), [Breaking Muscle](https://breakingmuscle.com/how-to-build-up-to-the-back-lever/), [FitnessVolt](https://fitnessvolt.com/calisthenics/back-lever/) | Rules and coaches |
| Human flag: bottom arm, hips, and 10, 8, 8 and 5 seconds | [Caliplaces](https://blog.caliplaces.com/posts/human-flag-progression), [calisthenics.com](https://calisthenics.com/how-to-do-human-flag-progressions/), [FitnessVolt](https://fitnessvolt.com/calisthenics/human-flag/) | Coaches and guides |
| Handstand: elbows, one line, pushing tall | [Breaking Muscle](https://breakingmuscle.com/learn/how-to-work-up-to-a-handstand-against-the-wall), [Calisteni](https://calisteniapp.com/articles/handstand-banana-to-straight), [BarBend](https://barbend.com/tips-stronger-handstands) | Coaches |
| L-sit and V-sit: arms, knees, leg height, and 30, 10 and 30 seconds | [Gymnastics federation age-group manual](https://www.gymnastics.sport/site/pages/education/agegroup-mag-manual-e.pdf), [FitnessVolt](https://fitnessvolt.com/l-sit-exercise-guide/), [Antranik](https://antranik.org/?p=6184), [BodyTree](https://bodytree-website.pages.dev/exercises/l-sit) | Rules, coaches and guides |

Findings from studies that shaped the design:

- One main correction at a time, given after the hold and not during it.
- In a trial of a phone squat coach, it flagged only about 28% of the bad squats. That is why
  the app never calls a hold perfect.
- Tendons can adapt more slowly than strength, which is why the next step mentions weeks.
