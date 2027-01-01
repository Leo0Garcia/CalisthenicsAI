# Filming your own clips

These clips test the classifier on people, cameras and places it has never seen.

## Before filming

1. Everyone who can be recognised in the video signs the consent form below. If
   someone has not signed, keep them out of the picture.
2. Give each athlete a code: p01, p02 and so on. Keep the list of names and codes
   away from the videos and out of the repo. Never put a name in a file name.
3. Only film skills the athlete can already do safely. Warm up, use mats, and stop if
   anything hurts.

## Camera

1. Put the phone on a tripod or something solid. Do not hold it.
2. Film front levers, back levers and planches from the side, moved a third of the way
   round to the feet. From straight side-on one leg hides the other, and a straddle looks
   like a full hold. Film handstands from the side, a third of the way round to the front or
   back, L-sits and V-sits from the side, and human flags, iron crosses and malteses from in
   front. Then film a few from other angles, because people will not all use the best one.
3. Keep the whole body in the picture for the whole clip, hands and feet included.
   Leave some space around it.
4. Use normal video at 30 or 60 frames per second. No slow motion, no filters, no
   zooming.
5. Landscape and portrait both work. Do not turn the phone during a clip.
6. Avoid bright windows behind the athlete.
7. The athlete should be the largest person in the picture. The program follows the
   large person who stays still during the hold, so a spotter standing close to the
   camera can be picked by mistake.

## Each clip

1. One hold per clip, about 10 seconds long.
2. Start about 2 seconds before the athlete moves into the hold, and stop about 2
   seconds after they come out.
3. Aim for at least five people, and every skill each of them can hold. A few people
   doing many skills says less than many people doing a few.
4. Also film some clips with no skill in them, such as hanging, swinging or walking up
   to the bar. Label these `none` and leave the hold times empty.

## Filling in the list of clips

1. Put the videos in `data/videos/`, which git ignores.
2. Copy `data/clips_template.csv` to `data/videos/clips.csv` and write one row per clip.
   - `video_file`: the file name, for example `p01_fl_1.mov`
   - `person_id`: the athlete's code
   - `skill`: `bl`, `fl`, `flag`, `ic`, `mal`, `oafl`, `oahs`, `pl`, `vsit` or `none`
   - `hold_start_s`, `hold_end_s`: when the hold starts and ends, in seconds from the
     start of the video. The hold starts when the body stops moving into position and
     ends when it starts to leave it.
   - `consent_confirmed`: `yes` only when you have the signed form. Anything else and
     the clip is refused.
3. Write the times down before looking at any predictions, so they cannot influence
   the labels.
4. Run:

```bash
uv sync --group pose
uv run yolo settings sync=False
uv run python -m calisthenicsai.data.extract
```

The second command turns off the pose library's anonymous usage statistics. The pose
model is downloaded the first time and then runs on your own computer.

5. Read the line printed for each clip. If the athlete was missing in many frames, or
   more than one person was seen, watch that clip before trusting its results.
   Check one-arm handstands with extra care, because pose models are weaker on people
   who are upside down.

## If someone withdraws

1. Delete their videos, including copies on the phone, in backups and in cloud storage.
2. Delete their rows from `data/videos/clips.csv`.
3. Delete `data/processed/own_keypoints.csv` and run the extraction again.
4. Work out any results again without them, and delete any picture or animation made
   from their clips.

## Consent form template

This is a template, not legal advice. The university may have its own ethics,
data protection and filming rules. Check with your tutor or the ethics team before
filming anyone. Do not film anyone under 18 with this form.

---

**Calisthenics video project: consent form**

Student running the project: ______________________  Contact: ______________________

**What is recorded.** Short videos of you doing calisthenics skills. Your face may be
visible. The sound may be recorded but is not used.

**What it is used for.** A computer program finds the position of your joints in each
frame, such as elbows, hips and knees. Those positions are used to test how well
another program recognises calisthenics skills. The videos are not used for anything
else.

**What is kept private.** The raw video is never published or shared. It is stored only
by the student named above, and is deleted by ____ / ____ / ______. Your name is not
stored with the video or the joint positions. You are given a code instead.

**What may be shared.** Overall results, such as "the program was right in 80% of
frames". Stick-figure drawings of your joint positions are shared only if you tick the
box below.

**Your choice.** Taking part is voluntary. You can say no, or stop at any time, without
giving a reason.

**How to withdraw.** Contact the student named above. Your videos and joint positions
will be deleted within 7 days, and future results will not include them. Results that
have already been published may not be possible to change.

Please tick:

- [ ] I am 18 or over.
- [ ] I have read this form and have been able to ask questions.
- [ ] I agree to be filmed and to my videos being used as described above.
- [ ] Optional: stick-figure drawings made from my videos may be shown publicly.

Name: ______________________  Signature: ______________________  Date: ____________
