# Anti-Money-Laundering-AML-Transaction-Processing-Project
Anti-Money Laundering (AML) Transaction Processing Project

## 이상거래 탐지 대시보드

기간 요약, 탐지 유형별 경보, 이상거래 목록, XAI 거래 관계망과 STR 보고서 초안 내보내기를 제공하는 Streamlit 대시보드입니다. 기능별 화면과 실행 방법은 [aml-streamlit-dashboard/README.md](aml-streamlit-dashboard/README.md)를 참고하세요.

![AML Dashboard](aml-streamlit-dashboard/docs/images/dashboard_overview.png)

## 결과 조회 API

FraudGT의 저장된 이상거래 점수, 유형 예측과 거래 설명을 조회합니다. 운영 데이터는 strict 평가의 테스트 거래 1,698건입니다. 팀의 SAML-D 원본 데이터와 같은 `transaction_id`를 사용합니다.

- [Swagger 데모](https://fraudgt-results-api.onrender.com/docs) · [OpenAPI JSON](https://fraudgt-results-api.onrender.com/openapi.json)
- [API 명세와 호출 예제](RESULTS_API.md#fraudgt-results-api-명세)
- [데이터베이스 구조, 적재 흐름과 SQL](RESULTS_API.md#results-api-데이터베이스와-sql)
- [로컬 실행, 배포와 운영 확인](RESULTS_API.md#results-api-빌드-배포와-운영)
- [API 소스 레포지터리](https://github.com/wnddnr0914/fraudgt-results-api) · [SAML-D 원본 DB 사용법](aml_database/SAML_README.md)
