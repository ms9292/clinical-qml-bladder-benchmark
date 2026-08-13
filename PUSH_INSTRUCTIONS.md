# GitHub 업로드 방법 — clinical-qml-bladder-benchmark

리포지토리 대상: **https://github.com/ms9292/clinical-qml-bladder-benchmark**
(리포 이름을 바꾸면 논문 Code-availability·cover letter의 URL도 같이 바꿔야 합니다 — 말씀만 주세요.)

이 폴더에는 **환자 데이터가 없습니다**(스캔 확인). 그대로 올리면 됩니다.

---

## 방법 A — git 명령어 (권장)

### 1) GitHub에서 빈 리포 생성
1. https://github.com/new 접속 (ms9292 계정 로그인)
2. Repository name: `clinical-qml-bladder-benchmark`
3. Public 선택, **README/License/.gitignore 체크 안 함**(이미 폴더에 있음) → Create repository

### 2) 로컬에서 push (Git Bash / WSL / PowerShell)
```bash
cd "C:/Users/urkim/Gdrive2025/NEW_UROMSKIM/paper work/new topics/QNN/github_clinical-qml-bladder-benchmark"
git init
git add .
git commit -m "Initial release: clinical QML benchmark (VQC/QSVC vs calibrated classical) + TCGA-BLCA external replication"
git branch -M main
git remote add origin https://github.com/ms9292/clinical-qml-bladder-benchmark.git
git push -u origin main
```
- 인증창이 뜨면 GitHub 계정으로 로그인(또는 Personal Access Token). 토큰 방식이면 https://github.com/settings/tokens 에서 `repo` 권한 토큰 발급 후 비밀번호 자리에 붙여넣기.

---

## 방법 B — 웹 브라우저 업로드 (git 없이)
1. GitHub에서 위 1)처럼 빈 리포 생성(이번엔 README 체크해도 됨).
2. 리포 페이지 → **Add file ▸ Upload files**
3. 이 폴더의 **모든 파일/하위폴더**를 드래그&드롭 (results_data/, tcga_external_replication/ 포함).
   - 폴더째 드래그하면 하위구조가 유지됩니다. 안 되면 폴더별로 반복.
4. Commit changes.

---

## 업로드 후 확인
- [ ] `README.md`가 리포 첫 화면에 보임
- [ ] `results_data/`, `tcga_external_replication/out_tcga_formal/` 폴더가 올라감
- [ ] 환자 데이터·식별정보 파일이 **없음**(이 세트엔 원래 없음)
- [ ] 논문 Code-availability URL과 리포 주소가 **정확히 일치**

## (선택) 인용용 DOI가 필요하면 — Zenodo
영구 인용 DOI를 원하면: https://zenodo.org 로그인 → GitHub 연동 → 이 리포 토글 ON → GitHub에서 **Release** 생성(v1.0.0) → Zenodo가 자동으로 DOI 발급. 그 DOI를 논문에 추가하면 리뷰어 선호도가 올라갑니다(지금은 필수 아님).

## 되돌리기/수정
- 파일 수정 후: `git add . && git commit -m "..." && git push`
- 리포 이름 변경 시: 논문·cover letter의 URL도 동일하게 수정 필요(알려주시면 제가 반영).
