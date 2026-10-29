# Filigrane audiovisuel ORTM

## Prérequis

Le backend utilise FFmpeg pour encoder et **FFprobe** pour valider chaque MP4
avant sa publication. Les deux exécutables doivent être disponibles dans le
`PATH` du processus qui lance FastAPI.

```powershell
cd Backend
python -m pip install -r requirements.txt
ffmpeg -version
ffprobe -version
uvicorn main:app --reload
```

Sous Windows, installer une distribution FFmpeg incluant `ffmpeg.exe` et
`ffprobe.exe`, puis ajouter son dossier `bin` au `PATH`. `imageio-ffmpeg` peut
fournir FFmpeg en secours, mais ne remplace pas FFprobe.

## Première configuration

1. Se connecter avec le rôle **Administrateur**.
2. Ouvrir **Filigrane vidéo** dans la navigation.
3. Importer le logo officiel au format PNG transparent ou SVG. Le JPEG fourni
   est aussi accepté et normalisé en PNG de rendu, mais ne possède pas de
   transparence : PNG/SVG reste préférable pour un habillage discret.
4. Régler la taille et l'opacité depuis l'administration, puis contrôler l'aperçu.
5. Enregistrer les réglages.

Le filigrane est affiché au centre de la vidéo. Son opacité peut être réglée
de 10 % à 100 % depuis l'administration. Le logo original et son PNG de rendu restent dans `uploads/watermarks/logos/`
et ne sont pas montés comme fichiers publics. Chaque changement visuel incrémente
la version du filigrane.

## Nouvelles vidéos

Lorsqu'un média `VIDEO` est importé avec un logo actif, son original est
conservé dans `original_file_path`, puis le traitement est placé dans la file
persistée (`PENDING`, `PROCESSING`, `COMPLETED` ou `FAILED`). Une fois FFprobe
validé, `chemin_fichier` est basculé vers le MP4 filigrané. Le lecteur et le
téléchargement continuent donc d'utiliser le chemin déjà employé par
l'application, sans exposer la source.

Le propriétaire, un valideur ou un administrateur peut obtenir l'original via
`GET /medias/{media_id}/original` avec la permission `media.download`.

## Règle de diffusion publique

Une vidéo est visible dans l'espace client uniquement lorsque son état est
`COMPLETED` et que son fichier filigrané existe. Tant que le rendu est en
attente, en cours ou en échec, elle est retirée du catalogue public et les
liens publics de lecture ou de téléchargement ne servent jamais l'original.
La validation d'une nouvelle vidéo publique est donc refusée avant la fin du
traitement. Si une archive déjà publique n'a pas de filigrane, lancez la
migration ci-dessous : elle restera masquée du portail jusqu'à son traitement.

## Migration des archives

Ne lancez jamais directement une migration en production :

1. Dans **Migration des vidéos existantes**, choisir le nombre de vidéos par
   lot (1 à 10) et cliquer sur **Simuler**.
2. Vérifier le nombre détecté, l'espace libre et l'estimation de stockage.
3. Cliquer sur **Lancer après confirmation** et confirmer la boîte de dialogue.
4. Suivre la progression; **Suspendre** prend effet à la fin du lot en cours et
   **Reprendre** relance uniquement les éléments restant en attente.
5. Utiliser **Relancer les échecs** pour ne remettre en file que les vidéos en
   erreur.

Avant le traitement réel, un instantané privé des métadonnées est écrit dans
`uploads/watermarks/metadata-backups/`. Les fichiers originaux ne sont ni
supprimés ni écrasés. Les sorties temporaires sont supprimées en cas d'échec;
une version filigranée n'est publiée qu'après validation FFprobe.

## Limites d'exploitation

La file utilise les tâches d'arrière-plan FastAPI et un verrou de processus;
elle traite jusqu'à trois vidéos en parallèle, en tenant compte du nombre de
cœurs CPU disponibles, afin d'accélérer les lots sans saturer la machine.
Pour un déploiement avec plusieurs processus ou plusieurs machines, exécuter un
seul worker applicatif pour ce module ou remplacer l'appel
`run_pending_watermarks` par la file partagée de l'infrastructure (Celery/RQ,
par exemple).

## Vérification

```powershell
cd Backend
python -m unittest discover -s tests -q

cd ../Front_ortm
npm run build
```
