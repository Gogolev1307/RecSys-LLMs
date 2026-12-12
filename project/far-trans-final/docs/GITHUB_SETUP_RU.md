# Как выложить итоговый проект на свой GitHub (Mac)

Используйте **свой существующий форк** `Gogolev1307/RecSys-LLMs`. Коммитить нужно исходный код, тесты и описание метода; исходный датасет FAR-Trans, выданный преподавателем GSB ZIP, prepared prompts и GPU-инструкцию публиковать не следует. Этот пакет уже очищен.

## Рекомендуемый способ: новая локальная копия, чтобы не нарушить HW2/HW3

1. Распакуйте `RecSys_GSB433_GitHub_Ready.zip` в `~/Downloads`. В ней должна быть папка `far-trans-final`.
2. В Terminal:

```bash
cd ~
git clone https://github.com/Gogolev1307/RecSys-LLMs.git RecSys-LLMs-final
cd ~/RecSys-LLMs-final
git switch -c final-gsb-recency-qwen
mkdir -p project/far-trans-final
cp -R ~/Downloads/RecSys_GSB433_GitHub_Ready/far-trans-final/. project/far-trans-final/
git status --short
git add project/far-trans-final
git diff --cached --stat
git commit -m "Initialize GSB433 recency-anchored Qwen project"
git push -u origin final-gsb-recency-qwen
```

Если выбранная папка распаковки отличается, откройте её в Finder и перетащите папку `far-trans-final` на терминал после набора `cp -R `, либо исправьте указанный путь.

Если Git сообщает, что `RecSys-LLMs-final` уже существует, **не удаляйте её без проверки**. Выберите новое имя клона (например, `RecSys-LLMs-final2`).

`git remote -v` должен показывать `Gogolev1307/RecSys-LLMs` в роли `origin`. **Не пушьте в `dryjins/RecSys-LLMs`.** `git push` может потребовать вход на GitHub, но пароль или токен нельзя отправлять в чат/коммит.

## Что дать членам команды

Ссылка на ветку:
`https://github.com/Gogolev1307/RecSys-LLMs/tree/final-gsb-recency-qwen`

Для прямых push-доступов: GitHub → Ваш форк → Settings → Collaborators / Access → Add people. Если не хотите давать права, коллеги могут создавать fork/PR. Каждый работает в своей ветке и сохраняет авторство коммитов.

## После пуша

Скачайте на собственном компьютере `FAR_Trans_GSB_Final_433_v2.zip` и FAR-Trans, затем в папке `project/far-trans-final` установите официальный пакет локально:

```bash
python3 scripts/install_official.py ~/Downloads/FAR_Trans_GSB_Final_433_v2.zip
python3 -m unittest discover -s tests -v
```

Далее получайте в локальной папке `outputs/` данные и результаты; они специально исключены из Git, но финальные доказательства можно передать команде отдельным архивом или по согласованному защищённому каналу.
