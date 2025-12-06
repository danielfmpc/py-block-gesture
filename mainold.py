import cv2
import mediapipe as mp


class DetectorMaos:
    """Classe responsavel pela dectecção das maos"""

    def __init__(self, modo=False, max_maos=3, decteccao_confianca=0.5,
                 rastreio_confianca=0.5, cor_pontos=(0, 0, 255), cor_conexoes=(255, 255, 255)
                 ):
        self.modo = modo
        self.max_maos = max_maos
        self.decteccao_confianca = decteccao_confianca
        self.rastreio_confianca = rastreio_confianca
        self.cor_pontos = cor_pontos
        self.cor_conexoes = cor_conexoes

        self.maos_mp = mp.solutions.hands
        self.maos = self.maos_mp.Hands(
            self.modo,
            self.max_maos,
            1,
            self.decteccao_confianca,
            self.rastreio_confianca
        )

        self.desenho_mp = mp.solutions.drawing_utils

        self.desenho_config_pontos = self.desenho_mp.DrawingSpec(
            color=self.cor_pontos)

        self.desenho_config_conexoes = self.desenho_mp.DrawingSpec(
            color=self.cor_conexoes)

    def encontrar_maos(self, image, desenho=True):
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        self.resultado = self.maos.process(image_rgb)

        if self.resultado.multi_hand_landmarks:
            for pontos in self.resultado.multi_hand_landmarks:
                if desenho:
                    self.desenho_mp.draw_landmarks(
                        image,
                        pontos,
                        self.maos_mp.HAND_CONNECTIONS,
                        self.desenho_config_pontos,
                        self.desenho_config_conexoes
                    )
        return image

    def encontrar_pontos(self, image, mao_num=0,
                         desenho=True, cor=(255, 0, 255), raio=7,
                         ponto_detectado=0
                         ):
        lista_pontos = []

        if self.resultado.multi_hand_landmarks:
            mao = self.resultado.multi_hand_landmarks[mao_num]

            for id, ponto in enumerate(mao.landmark):
                altura, largura, _ = image.shape

                centro_x, centro_y = int(
                    ponto.x * largura), int(ponto.y * altura)

                lista_pontos.append([id, centro_x, centro_y])

                if desenho:
                    if id == ponto_detectado:
                        cv2.circle(
                            image,
                            (centro_x, centro_y),
                            raio,
                            cor,
                            cv2.FILLED
                        )

        return lista_pontos


def main():
    cap = cv2.VideoCapture(0)

    detector = DetectorMaos(cor_conexoes=(255, 0, 0), cor_pontos=(255, 0, 255))

    while True:
        _, image = cap.read()

        image = cv2.flip(image, 1)

        image = detector.encontrar_maos(image)

        lista_pontos = detector.encontrar_pontos(image, 8)

        cv2.imshow('Captura', image)

        cv2.waitKey(1)


if __name__ == "__main__":
    main()
