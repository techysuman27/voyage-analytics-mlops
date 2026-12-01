// ─────────────────────────────────────────────────────────────────────────────
// Voyage Analytics CI/CD pipeline (Phase 9)
//
// Runs on every new commit to main (Jenkins polls the repository every 2 minutes):
//   Checkout → Unit tests → Build image → Smoke test image → Deploy to Kubernetes → Verify deployment
// Any failing stage stops the pipeline: nothing untested is ever deployed. If the deployment
// itself fails, Jenkins rolls Kubernetes back to the previous version automatically.
//
// The Jenkins container drives the PC's Docker engine (mounted socket) and the Kubernetes
// cluster (kubeconfig); see 07_jenkins/.
// ─────────────────────────────────────────────────────────────────────────────
pipeline {
  agent any

  options {
    timestamps()
    timeout(time: 30, unit: 'MINUTES')
    buildDiscarder(logRotator(numToKeepStr: '20'))
  }

  parameters {
    booleanParam(name: 'DEPLOY', defaultValue: true, description: 'Deploy to Kubernetes after the image passes its smoke test')
  }

  environment {
    // One moving tag: the previous CI image stays on disk, so its package layer is reused as
    // cache (deleting it after each build made every test stage reinstall everything: ~3 min)
    CI_IMAGE   = 'voyage-ci:latest'
    SMOKE_NAME = "voyage-smoke-${env.BUILD_NUMBER}"
    SMOKE_PORT = '18090'
    NAMESPACE  = 'voyage'
  }

  stages {
    stage('Checkout') {
      steps {
        script {
          env.GIT_SHORT = sh(script: 'git rev-parse --short HEAD', returnStdout: true).trim()
          env.API_IMAGE = "voyage-api:git-${env.GIT_SHORT}"
          currentBuild.description = "commit ${env.GIT_SHORT} → ${env.API_IMAGE}"
        }
        sh 'git log -1 --format="Commit %h by %an: %s"'
      }
    }

    stage('Unit tests') {
      steps {
        sh 'docker build -q -f 07_jenkins/Dockerfile.ci -t "$CI_IMAGE" .'
        // run pytest in a clean container, then copy the JUnit report out (the container
        // is a sibling of Jenkins on the PC's Docker engine, so we copy instead of mounting)
        sh '''
          docker rm -f "ci-tests-$BUILD_NUMBER" >/dev/null 2>&1 || true
          set +e
          docker run --name "ci-tests-$BUILD_NUMBER" "$CI_IMAGE" python -m pytest -q -p no:cacheprovider --junitxml=/tmp/junit.xml
          status=$?
          set -e
          docker cp "ci-tests-$BUILD_NUMBER:/tmp/junit.xml" junit.xml || true
          docker rm -f "ci-tests-$BUILD_NUMBER" >/dev/null
          exit $status
        '''
      }
      post { always { junit allowEmptyResults: true, testResults: 'junit.xml' } }
    }

    stage('Build image') {
      steps {
        sh 'docker build -q -f 04_docker/Dockerfile.api -t "$API_IMAGE" .'
        sh 'docker image ls "$API_IMAGE" --format "built {{.Repository}}:{{.Tag}} ({{.Size}})"'
      }
    }

    stage('Smoke test image') {
      steps {
        sh 'docker rm -f "$SMOKE_NAME" >/dev/null 2>&1 || true'
        sh 'docker run -d --name "$SMOKE_NAME" -p "$SMOKE_PORT:8000" "$API_IMAGE"'
        // the smoke test runs in the CI image and reaches the new container through the PC
        sh 'docker run --rm "$CI_IMAGE" python 04_docker/smoke_test.py --base "http://host.docker.internal:$SMOKE_PORT" --wait 90'
      }
      post { always { sh 'docker rm -f "$SMOKE_NAME" >/dev/null 2>&1 || true' } }
    }

    stage('Deploy to Kubernetes') {
      when { expression { return params.DEPLOY } }
      steps {
        sh 'kubectl -n "$NAMESPACE" get deployment voyage-api -o jsonpath="{.spec.template.spec.containers[0].image}" > previous_image.txt'
        sh 'echo "previous image: $(cat previous_image.txt) → new image: $API_IMAGE"'
        sh 'kubectl -n "$NAMESPACE" set image deployment/voyage-api api="$API_IMAGE"'
        sh 'kubectl -n "$NAMESPACE" annotate deployment/voyage-api --overwrite kubernetes.io/change-cause="Jenkins build $BUILD_NUMBER: $API_IMAGE"'
        sh 'kubectl -n "$NAMESPACE" rollout status deployment/voyage-api --timeout=240s'
      }
      post {
        failure {
          echo 'Deployment failed: rolling back to the previous version'
          sh 'kubectl -n "$NAMESPACE" rollout undo deployment/voyage-api && kubectl -n "$NAMESPACE" rollout status deployment/voyage-api --timeout=240s'
        }
      }
    }

    stage('Verify deployment') {
      when { expression { return params.DEPLOY } }
      steps {
        sh 'docker run --rm "$CI_IMAGE" python 04_docker/smoke_test.py --base http://host.docker.internal:8080 --wait 60'
        sh 'kubectl -n "$NAMESPACE" rollout history deployment/voyage-api | tail -3'
      }
      post {
        failure {
          echo 'Deployed version failed its checks: rolling back'
          sh 'kubectl -n "$NAMESPACE" rollout undo deployment/voyage-api && kubectl -n "$NAMESPACE" rollout status deployment/voyage-api --timeout=240s'
        }
      }
    }
  }

  post {
    always {
      // remove only OUR superseded CI images (untagged, labelled voyage.ci), never anything else
      sh 'docker image prune -f --filter "label=voyage.ci=true" >/dev/null 2>&1 || true'
    }
    success { echo "Released ${env.API_IMAGE}" }
    failure { echo 'Pipeline failed: the version in service was not changed (or was rolled back).' }
  }
}
