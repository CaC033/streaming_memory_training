# 读取这一环丢掉的题（LVBench，原选项顺序，零 GPU）

- 细节库答错且 WeMM（位置已知，30 秒不合并）答对：83 题；其中 Qwen 读证据段（ovo-118 只训 LoRA）答对 23，答错 60

## 1 按题型

| 题型 | 细节库错且 WeMM 对 | Qwen 读本段答对 | Qwen 读别的视频的段答对 | 只给问题答对 |
|---|---|---|---|---|
| entity recognition | 30 | 8 | 7 | 5 |
| event understanding | 41 | 14 | 8 | 10 |
| key information retrieval | 3 | 0 | 0 | 0 |
| reasoning | 4 | 1 | 1 | 2 |
| summarization | 1 | 0 | 0 | 0 |
| temporal grounding | 4 | 0 | 1 | 0 |

## 2 按证据长度（30 秒段数）

| 证据段数 | 题数 | Qwen 读本段答对 | 别的视频的段答对 |
|---|---|---|---|
| 1 段 | 38 | 11 | 8 |
| 2–3 段 | 34 | 9 | 6 |
| 4–8 段 | 7 | 1 | 1 |
| 超过 8 段 | 4 | 2 | 2 |

## 3 答错的那些题里，片段有没有改变答案

- 答错的 60 题：读本段选的选项与“只给问题”相同 37 题，不同 23 题；与“读别的视频的段”相同 43 题
- 正确选项的对数概率，读本段 − 只给问题：答错的题平均 +0.35（其中上升的 38 题），答对的题平均 +0.41；读别的视频的段 − 只给问题：答错的题 +0.20，答对的题 +0.03
- 对照（全部 314 题）：读本段 − 只给问题 平均 +0.26，读别的视频的段 +0.11

## 4 抽样原题（答错的题，按题型轮流取）

- [event understanding｜证据 3 段] What happens to the vlogger family members after trying to shoot the birds?  选项：A. They are attacked by the bird；B. They get lost；C. They break they gun accidently；D. Their car gets stuck in the snow  正确 D，读本段选 C，只给问题选 C
- [entity recognition｜证据 1 段] What color is the oxygen tank that appears the last in the video?  选项：A. Blue；B. Red；C. Black；D. Yellow  正确 D，读本段选 C，只给问题选 C
- [reasoning｜证据 2 段] What is the most possible relationship between the woman in white robe and the vlogger?  选项：A. Teacher-student relationship；B. Friendship；C. Brother-sister relationship；D. Boyfriend and girlfriend  正确 D，读本段选 A，只给问题选 C
- [key information retrieval｜证据 2 段] What are the people holding a torch in their hand doing at night?  选项：A. They are hiking；B. They are fishing；C. They are hunting；D. They are cooking  正确 B，读本段选 C，只给问题选 C
- [temporal grounding｜证据 1 段] What appears on the screen at 21:57?  选项：A. To personalize and navigate your PC；B. The trusted tools you need；C. To bring Bing to ChatGPT；D. To build next generation  正确 B，读本段选 A，只给问题选 C
- [summarization｜证据 2 段] After exiting the airport, what does the vlogger team do before seeking directions from an elder?  选项：A. They visit different places, including a theater, the national museum, and a restaurant；B. They eat at different places, including a restaurant, a local shop, and a gelato shop；C. They eat at different places, including a restaurant, a local shop, and a coffee shop；D. They visit different places, including a theater, the national museum, and an abandoned amusement park  正确 D，读本段选 A，只给问题选 C
- [event understanding｜证据 2 段] Where do the man and the woman sit at where the woman is eating a pear?  选项：A. A river；B. A fountain；C. A street corner；D. A park bench  正确 B，读本段选 D，只给问题选 C
- [entity recognition｜证据 1 段] What color of coat does Melania Trump wear for the meeting that is hosted at Helsinki, Finland?  选项：A. Green；B. Dark blue；C. Bright red；D. Yellow  正确 D，读本段选 B，只给问题选 B
- [reasoning｜证据 3 段] What is the relationship between the lady in blue clothes and the kid in yellow clothes?  选项：A. Friendship；B. Stranger relationship；C. Mother-child relationship；D. Teacher-student relationship  正确 D，读本段选 C，只给问题选 C
- [key information retrieval｜证据 1 段] When does the vlogger go out again?  选项：A. 9 a.m；B. 10 a.m；C. 9.30 a.m；D. 8 a.m  正确 D，读本段选 C，只给问题选 C
- [temporal grounding｜证据 2 段] What do the people do from 29:27-29:33?  选项：A. They read books；B. They dance；C. The use the computer；D. The sing songs  正确 A，读本段选 C，只给问题选 C
- [event understanding｜证据 11 段] What is the man primarily exercising today?  选项：A. Core muscles；B. Cardiovascular system；C. Upper body；D. Lower body  正确 D，读本段选 A，只给问题选 C
- [entity recognition｜证据 1 段] What color are the gloves when cleaning parts?  选项：A. Black；B. Red；C. Blue；D. Green  正确 D，读本段选 A，只给问题选 C
- [reasoning｜证据 1 段] Why does the girl pick up a handful of water during 43:22-43:27?  选项：A. Because she wants to wash her face；B. Because she wants to drink water；C. Because she wants to water the flowers；D. Because she wants to give the boy water  正确 C，读本段选 D，只给问题选 C
- [key information retrieval｜证据 1 段] What is the number of the student trainer that is further away from the camera compared to the 9772 student trainer?  选项：A. 9964；B. 9946；C. 9679；D. 9619  正确 D，读本段选 C，只给问题选 C
- [temporal grounding｜证据 5 段] Where does the conversation happen from 18:55-20:55?  选项：A. A beach；B. A hotel；C. An amusement park；D. A park  正确 D，读本段选 C，只给问题选 C
- [event understanding｜证据 1 段] What happens when the boy is writing a letter for the first time?  选项：A. The cat scratches the sheet；B. The cow bites the sheet；C. The dog barks at someone；D. The dog bites the sheet  正确 B，读本段选 A，只给问题选 A
- [entity recognition｜证据 1 段] What appears on the screen after the fictional character from the man's book appears in the air for the first time, traveling between buildings?  选项：A. The book；B. A butterfly；C. A rainbow；D. A plane  正确 C，读本段选 B，只给问题选 B
- [temporal grounding｜证据 4 段] Why are the vlogger family members so happy at 22:03?  选项：A. They catch a king crab by themselves and it taste good；B. They buy a king crab and it taste good；C. They have starve for a long time；D. The locals present him with a king crab and it taste good  正确 D，读本段选 A，只给问题选 A
- [event understanding｜证据 1 段] When the action of scooping out fried food appears for the first time, what kind of food is scooped out?  选项：A. Broccoli；B. Fries；C. Meat；D. Hamburger  正确 A，读本段选 B，只给问题选 B
- [entity recognition｜证据 2 段] What evidence can be used to infer the vlog is filmed on two days?  选项：A. The words written on the screen；B. The difference in makeup on the vlogger's face；C. The date on the vlogger's phone；D. The sun changes to moon through the vlogger's sunglasses  正确 D，读本段选 C，只给问题选 C
- [event understanding｜证据 2 段] What does the vlogger family do after buying fishing stuffs?  选项：A. Have meal in KFC；B. Go fishing；C. Have meal in Airport Pizza；D. Go swimming  正确 C，读本段选 B，只给问题选 B
- [entity recognition｜证据 3 段] What job is the man in red responsible for?  选项：A. Cleaning the seats；B. Restoring the seats；C. Adjusting the seat；D. Stripping the seats  正确 D，读本段选 B，只给问题选 C
- [event understanding｜证据 4 段] What are the vlogger family members doing at 34:33?  选项：A. They are visiting museums；B. They are learning knowledge of moose；C. They are buying gifts；D. They are having meal  正确 C，读本段选 B，只给问题选 B
- [entity recognition｜证据 1 段] Who are the two people who appear in the next frame after Evan Osnos finishes speaking?  选项：A. Trump and Biden；B. Obama and Putin；C. Obama and Trump；D. Obama and Biden  正确 D，读本段选 C，只给问题选 C
- [event understanding｜证据 1 段] Where does the black bird on the beach take the little girl to?  选项：A. A river；B. A palace；C. A mountain；D. A garden  正确 B，读本段选 A，只给问题选 C
- [entity recognition｜证据 1 段] What tools does a woman wearing black glasses and silver earrings first use to work?  选项：A. Scissors；B. Knife；C. Pen；D. Ruler  正确 A，读本段选 C，只给问题选 C
- [event understanding｜证据 2 段] What happens after the boy and the cat meet the dog for the first time?  选项：A. They clean the house；B. They meet the guest；C. They wash the dish；D. They eat the food  正确 A，读本段选 C，只给问题选 B
- [entity recognition｜证据 1 段] What instruments do the prince and princess play respectively during the performance?  选项：A. Both the prince and the princess are playing the guitar；B. The prince is playing the guitar and the princess is playing the drum set；C. The prince is playing the guitar and the princess is playing the piano；D. The prince plays the drum set and the princess plays the guitar  正确 D，读本段选 C，只给问题选 C
- [event understanding｜证据 2 段] What did the audience do first after the soldiers wearing red hats shouted?  选项：A. They didn't do anything；B. They applauded；C. They squatted down；D. They stood up  正确 D，读本段选 B，只给问题选 C

## 5 抽样原题（答对的题）

- [event understanding｜证据 3 段] What best summarizes the first half of the events when the woman and the man meet for the third time?  选项：A. They walk for a while and then sit down at the patio of a coffee shop. She eats, drinks, and smokes while the man stares at her. She goes to a beach；B. They walk for a while and then sit down at the patio of a coffee shop. She eats, drinks, and smokes while the man reads a book. He then leaves；C. They walk for a while and then sit down at the patio of a coffee shop. She eats, drinks, and smokes while the man stares at her. She then sits near a rive；D. They walk for a while and then sit down at the patio of a coffee shop. She eats, drinks, and smokes while the man stares at her. He then leaves  正确 C，只给问题选 C
- [entity recognition｜证据 2 段] What does the woman do before throwing the Coca-Cola can into the air?  选项：A. She dances with people；B. She throws her shoe away；C. She walks barefoot；D. She fights with a police  正确 A，只给问题选 C
- [event understanding｜证据 2 段] What does the woman do after she sees a rolling stone on the ground  选项：A. She runs away；B. She goes to meet the man；C. She throws her shoe away；D. She dances with people  正确 C，只给问题选 C
- [event understanding｜证据 1 段] When does the man meet the woman for the last time?  选项：A. Autumn；B. Winter；C. Spring；D. Summer  正确 C，只给问题选 C
- [entity recognition｜证据 1 段] What color are the clothes on the two men playing the trumpet?  选项：A. Blue；B. Yellow；C. Lilac；D. Rose  正确 C，只给问题选 C
- [event understanding｜证据 1 段] Why is the king so happy after using the telescope?  选项：A. Because the king is curious about binoculars；B. Because he sees his children greeting him；C. Because he sees the first prize；D. The villain makes a fool of himself because his sleigh caught fire  正确 D，只给问题选 C
- [event understanding｜证据 1 段] After two groups of people collide, which direction do the six people wearing the same outfit go to?  选项：A. All but one go in the opposite direction；B. To the opposite direction of the other group；C. To the same direction as the other group；D. Some go to the opposite direction of the other group, some go to the same direction as the other group  正确 C，只给问题选 C
- [event understanding｜证据 1 段] After the performance of three people riding on top of each other, what's the next performance?  选项：A. Dance performance；B. Nunchaku performance；C. Somersault performance；D. Kite flying performance  正确 B，只给问题选 C
- [entity recognition｜证据 3 段] Where does the man with long nose spend his night?  选项：A. In an inn；B. In a moutain；C. Near a river；D. On the roof of the government building  正确 C，只给问题选 C
- [entity recognition｜证据 121 段] What appears first after the cast list?  选项：A. A book with a white cover；B. A book with a yellow cover；C. A book with a pink cover；D. A book with a dark blue cover  正确 D，只给问题选 A
- [entity recognition｜证据 1 段] What does the queen living in the palace have?  选项：A. A big garden；B. A big bed；C. A big sculpture；D. A big mirror  正确 D，只给问题选 C
- [event understanding｜证据 2 段] What happens after the boy looks very down in the middle of the man and the woman?  选项：A. The cat eats and the boy packs the luggage；B. The boy eats and the cat packs the luggage；C. The cat writes and the boy packs the luggage；D. The boy writes and the cat packs the luggage  正确 D，只给问题选 A
